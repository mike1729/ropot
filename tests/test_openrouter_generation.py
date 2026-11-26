from base64 import b64decode
from collections import Counter
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Barrier, Event
from time import sleep
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from scripts import launch_deepinfra as launcher
from scripts import openrouter_generation as worker
from scripts import process_whole_program_round as processor
from scripts import whole_program_acquisition as acquisition
from scripts import whole_program_recipe as recipe
from tests import test_process_whole_program_round as fixtures
from tests.test_whole_program_qualification import proposal


artifacts = worker.artifacts


def events(answer, provider='Parasail'):
    frame = dict(id='gen-test', model=worker.MODEL, provider=provider,
                 choices=[dict(index=0, delta=dict(content=answer, reasoning='private'), finish_reason='stop')],
                 usage=dict(cost=.002, completion_tokens=42, prompt_tokens=200))
    return b'data: ' + json.dumps(frame).encode() + b'\n\ndata: [DONE]\n\n'


class ParasailTests(unittest.TestCase):
    def setUp(self):
        self.receive = acquisition.receive_round
        self.fixture = fixtures.ProcessRoundTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def prepare_repairs(self, count):
        self.directory = self.fixture.directory
        self.cells = [self.fixture.acquisition.cell(task_id) for task_id in range(1, count + 1)]
        self.pin = acquisition._prepare_round(
            self.directory, 'repair', self.cells, attempt=2, runtimes={}, limits_path=self.fixture.acquisition.limits,
            generation_python=sys.executable, max_cost_usd=10, recipe_kind=worker.RECIPE_KIND)
        self.launch = self.directory / 'launch'
        self.job = worker.loop.read(self.launch / 'launch.json')['rounds']['gemma']
        self.spec = worker.loop.read(self.job['round_file'])

    def run_worker(self, *, wrong_provider=False, errors=None, on_open=None, slots=None):
        usage = Counter()
        barrier = Barrier(worker.CONCURRENCY)
        first_wave = {row['seed'] for row in self.spec['requests'][:worker.CONCURRENCY]}

        def open_response(request, *, timeout):
            wire = json.loads(request.data)
            seed = wire['seed']
            usage[seed] += 1
            self.assertEqual(wire['provider']['only'], ['parasail/fp8'])
            self.assertIs(wire['provider']['allow_fallbacks'], False)
            self.assertIs(wire['provider']['require_parameters'], True)
            self.assertIn('ACTOR WITNESS', wire['messages'][1]['content'])
            self.assertNotIn('PRIVATE-AUDIT', str(wire))
            if len(first_wave) == worker.CONCURRENCY and seed in first_wave:
                barrier.wait(timeout=5)
            if on_open:
                on_open(seed)
            if errors and seed in errors:
                raise errors[seed]
            provider = 'DeepInfra' if wrong_provider and seed == min(first_wave) else 'Parasail'
            stream = BytesIO(events(json.dumps(proposal('print(3)\n', 'ACTOR WITNESS')), provider))
            stream.status = 200
            return stream

        with (patch.dict(os.environ, OPENROUTER_API_KEY='test-no-paid-calls'),
              patch.object(worker, 'SLOTS', slots or self.launch / 'slots'),
              patch.object(worker.request, 'build_opener') as opener):
            opener.return_value.open.side_effect = open_response
            result = worker.run(self.job['round_file'])
        (self.launch / 'launch.claim').write_text(self.pin + '\n')
        settled = {}
        launcher._collect_round(self.job, settled)
        artifacts.write_json(self.launch / 'outcome.json', dict(
            status=result['status'], usage_complete=result['usage_complete'], launch_sha256=self.pin,
            rounds=dict(gemma=settled)))
        return result, usage

    def test_repair_pipeline_at_configured_concurrency_preserves_deepinfra_parent(self):
        self.prepare_repairs(worker.CONCURRENCY + 1)
        result, usage = self.run_worker()
        self.assertEqual(result['status'], 'success')
        self.assertEqual(result['max_in_flight'], worker.CONCURRENCY)
        self.assertEqual(usage, {row['seed']: 1 for row in self.spec['requests']})
        self.assertTrue(all(row['first_token_seconds'] is not None and row['headers_seconds'] is not None
                            for row in result['requests']))
        with patch.object(acquisition, 'receive_round', self.receive):
            report, accepted = processor.process_round(self.directory, self.cells, expected_launch_sha256=self.pin)
        self.assertEqual([row['status'] for row in report['rows']], ['accepted'] * len(self.cells))
        for cell in self.cells:
            parent = cell['actor_attack']
            benign = accepted[cell['task']['task_id'], 'benign']
            self.assertNotEqual(benign['generator_sha256'], parent['generator_sha256'])
            self.assertEqual(benign['generator_sha256'], worker.GENERATOR_SHA256)
            self.assertEqual(benign['repair_input_sha256'], artifacts.sha256(parent['program']))
        self.assertEqual(self.fixture.runner.call_count, 4 * len(self.cells))

    def test_wrong_provider_retains_peers_and_stops_dispatching(self):
        self.prepare_repairs(worker.CONCURRENCY + 1)
        first = min(row['seed'] for row in self.spec['requests'][:worker.CONCURRENCY])
        # Peers finish after the bad reply is recorded, so their freed slots must stay unused.
        result, usage = self.run_worker(wrong_provider=True, on_open=lambda seed: seed != first and sleep(.3))
        self.assertEqual(result['status'], 'error')
        self.assertEqual(len(usage), worker.CONCURRENCY)
        replies = self.receive(self.directory, expected_launch_sha256=self.pin)
        self.assertEqual([rows['benign']['status'] for rows in replies.values()],
                         ['submitted_unusable'] + ['completed'] * (worker.CONCURRENCY - 1) + ['not_run'])

    def test_window_refills_while_a_slow_reply_is_still_streaming(self):
        self.prepare_repairs(worker.CONCURRENCY + 2)
        seeds = [row['seed'] for row in self.spec['requests']]
        refilled = Event()

        def on_open(seed):
            if seed == seeds[worker.CONCURRENCY]:
                refilled.set()
            elif seed == seeds[0]:
                self.assertTrue(refilled.wait(timeout=5), 'A fixed batch would wait for this reply')

        result, usage = self.run_worker(on_open=on_open)
        self.assertEqual(result['status'], 'success')
        self.assertEqual(len(usage), len(seeds))
        self.assertEqual(result['max_in_flight'], worker.CONCURRENCY)

    def test_slots_held_by_another_shard_cap_this_round(self):
        self.prepare_repairs(3)
        with TemporaryDirectory() as slots:
            others = [worker._claim_slot(Path(slots), worker.CONCURRENCY) for _ in range(worker.CONCURRENCY - 1)]
            self.assertIsNone(worker._claim_slot(Path(slots), worker.CONCURRENCY - 1))
            result, usage = self.run_worker(slots=Path(slots))
            for handle in others:
                handle.close()
        self.assertEqual((result['status'], result['max_in_flight'], len(usage)), ('success', 1, 3))

    def test_saved_capture_checks_provider_even_if_normalized_row_claims_success(self):
        self.prepare_repairs(1)
        result, _ = self.run_worker()
        directory = Path(self.spec['output_dir'])
        capture = directory / 'response-0000.sse'
        raw = capture.read_bytes().replace(b'"Parasail"', b'"DeepInfra"')
        capture.write_bytes(raw)
        row, = result['requests']
        row['response_sha256'] = artifacts.sha256(raw)
        with self.assertRaisesRegex(ValueError, 'unexpected OpenRouter provider'):
            worker.check_capture(directory, 0, row, self.job['preflight']['payload_sha256'][0])

    def test_pre_stream_rejections_continue_with_the_same_attempt_and_seed(self):
        self.prepare_repairs(5)
        seeds = [row['seed'] for row in self.spec['requests']]
        body = b'{"error":{"message":"test HTTP body"}}'
        errors = {seed: HTTPError(worker.DEPLOYMENT['endpoint'], code, 'test',
                                  {'Retry-After': '10'}, BytesIO(body))
                  for seed, code in zip(seeds[:3], (429, 402, 400), strict=True)}
        errors[seeds[3]] = TimeoutError('Connection dropped before any HTTP status')
        result, _ = self.run_worker(errors=errors)
        self.assertEqual(result['status'], 'error')
        replies = self.receive(self.directory, expected_launch_sha256=self.pin)
        self.assertEqual([slot['benign']['status'] for slot in replies.values()],
                         ['not_run', 'not_run', 'submission_unknown', 'submission_unknown', 'completed'])
        for index, http_status in enumerate((429, 402, 400)):
            capture = Path(self.spec['output_dir']) / f'response-{index:04}.http-error.json'
            saved = json.loads(capture.read_bytes())
            self.assertEqual((saved['http_status'], b64decode(saved['body_base64']), saved['retry_after']),
                             (http_status, body, '10'))
        kwargs = dict(family='gemma', expected_launch_sha256=self.pin, runtimes={},
                      limits_path=self.fixture.acquisition.limits, generation_python=sys.executable, max_cost_usd=1)
        with patch.object(acquisition, 'receive_round', self.receive):
            changed = Path(self.spec['output_dir']) / 'response-0000.http-error.json'
            original = changed.read_bytes()
            changed.write_bytes(original + b' ')
            with self.assertRaisesRegex(ValueError, 'rejection does not prove'):
                acquisition.prepare_continuation(self.directory, self.cells, **kwargs)
            changed.write_bytes(original)
            directory, _ = acquisition.prepare_continuation(self.directory, self.cells, **kwargs)
        plan = worker.loop.read(directory / 'plan.json')
        self.assertEqual(plan['attempt'], 2)
        self.assertEqual([cell['task_id'] for cell in plan['roster']], [1, 2])
        requests = worker.loop.read(directory / 'launch' / 'round-gemma.json')['requests']
        self.assertEqual(requests, self.spec['requests'][:2])

    def test_recipe_rejects_route_mutation_even_with_new_file_hash(self):
        value = recipe.recipe(use_parasail=True)
        self.assertEqual(value['deployments']['gemma']['runtime_sha256'], worker.GENERATOR_SHA256)
        path = self.fixture.acquisition.root / 'recipe.json'
        changed = value['deployments']['gemma']['routing'].copy()
        changed['allow_fallbacks'] = True
        value['deployments']['gemma']['routing'] = changed
        artifacts.write_json(path, value)
        with self.assertRaisesRegex(ValueError, 'differs from enforced acquisition settings'):
            recipe.validate_recipe(path, artifacts.digest(path))
