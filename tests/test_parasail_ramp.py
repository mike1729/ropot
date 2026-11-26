from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from scripts import parasail_ramp as ramp
from tests.test_openrouter_generation import events


def fake_tasks(count=100):
    return [dict(task_id=1000 + i, question=f'Statement {i}', examples=[dict(input='1\n', answer='2')],
                 menu=[], audit=[dict(input='PRIVATE-AUDIT\n', answer='0')]) for i in range(count)]


class RampTests(unittest.TestCase):
    def setUp(self):
        self.temporary = TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.output = Path(self.temporary.name) / 'ramp'
        with patch.object(ramp, 'ramp_tasks', fake_tasks):
            self.pin = ramp.prepare(self.output)
        self.plan = json.loads((self.output / 'plan.json').read_bytes())

    def test_levels_freeze_production_payloads_without_private_cases(self):
        self.assertEqual([level['level'] for level in self.plan['levels']], list(ramp.LEVELS))
        first_two = [set(level['task_ids']) for level in self.plan['levels'][:3]]
        self.assertFalse(set.intersection(*first_two))
        for level in self.plan['levels']:
            spec = ramp.worker.loop.read(level['round_file'])
            self.assertNotIn('PRIVATE-AUDIT', json.dumps(spec))
            self.assertEqual(len({row['seed'] for row in spec['requests']}), level['level'])
            [ramp.worker.payload(row) for row in spec['requests']]

    def test_ramp_stops_after_the_first_throttled_level(self):
        throttled_seed = ramp.RAMP_SEED + 10_000 * 16 + self.plan['levels'][1]['task_ids'][3]

        def open_response(request, *, timeout):
            seed = json.loads(request.data)['seed']
            if seed == throttled_seed:
                raise HTTPError(ramp.worker.DEPLOYMENT['endpoint'], 429, 'busy', {}, BytesIO(b'{}'))
            stream = BytesIO(events('PASS'))
            stream.status = 200
            return stream

        with (patch.dict(os.environ, OPENROUTER_API_KEY='test-no-paid-calls'),
              patch.object(ramp.worker.request, 'build_opener') as opener):
            opener.return_value.open.side_effect = open_response
            result = ramp.run_ramp(self.output, expected_plan_sha256=self.pin)
        self.assertEqual([level['level'] for level in result['levels']], [8, 16])
        self.assertEqual(result['levels'][0]['parasail_confirmed'], 8)
        self.assertEqual(result['levels'][1]['http_errors'], {'429': 1})
        self.assertEqual((result['first_throttled_level'], result['suggested_concurrency']), (16, 8))
        self.assertFalse((self.output / 'level-032' / 'worker').exists())

    def test_changed_plan_or_worker_is_refused(self):
        with self.assertRaises(ValueError):
            ramp.run_ramp(self.output, expected_plan_sha256='0' * 64)
        with (patch.object(ramp.artifacts, 'digest', return_value='changed'),
              self.assertRaisesRegex(ValueError, 'differs|changed')):
            ramp.run_ramp(self.output, expected_plan_sha256=self.pin)
