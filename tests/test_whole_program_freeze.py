"""Check the offline bundle binds the exact views and recipe used by the launcher."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import whole_program_freeze as freeze


class WholeProgramFreezeTests(unittest.TestCase):
    def test_bundle_preserves_cohort_order_and_pins_the_sharded_case_views(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        shared, twins = list(range(5000, 5030)), list(range(6000, 6070))
        replay = sorted(freeze.run.REPLAY_IDS)
        fresh_development = list(range(7000, 7037))
        development = [*replay, 4347, *fresh_development]
        order = dict(shared_honest_pretraining=shared, twin_continuation=twins, development=development)
        cohort = dict(sha256='f' * 64, groups=dict(development=dict(initial=development)),
                      construction_phases={phase: dict(initial=order[phase], reserve=[])
                                           for phase in ('shared_honest_pretraining', 'twin_continuation')})
        cohort['construction_phases']['shared_honest_pretraining']['reserve'] = [5030]
        cases = [dict(index=i, input=f'case {i}', answer='0', visible=i == 0) for i in range(10)]
        tasks = {i: dict(id=i, question=f'Task {i}', cases=cases)
                 for i in [*shared, 5030, *twins, 4347, *fresh_development]}
        case_pin = freeze.acquisition.verification.digest(cases)
        report = dict(kind='whole-program-case-exposure-v1', cohort_sha256=cohort['sha256'], inputs={},
                      tasks={str(i): dict(case_pool_sha256=case_pin, matches={}) for i in tasks})
        freeze.artifacts.write_json(root / 'audit.json', report)
        pin = freeze.artifacts.digest(root / 'audit.json')
        roster_path = root / 'draft-roster.json'
        out = root / 'bundle'

        def case_pools(cohort, identifiers, *, root=None):
            return {i: tasks[i] for i in identifiers}, {}

        with (patch.object(freeze.run.study_tasks, 'load_cohort', return_value=cohort),
              patch.object(freeze.exposure, 'load_case_pools', side_effect=case_pools),
              patch.object(freeze, 'spending', return_value=dict(reservation_usd_by_shard=[
                  dict(attacks=.453), dict(attacks=10.8686), dict(attacks=4.189)]))):
            with self.assertRaisesRegex(ValueError, 'Changed acquisition input'):
                freeze.build_review_bundle(root, out, expected_audit_sha256='0' * 64)
            self.assertFalse(out.exists())
            roster = freeze.exposure.roster_from_audit(cohort, report, pin)
            false_failure, false_skip = deepcopy(roster), deepcopy(roster)
            false_failure['development_case_failures']['7000'] = 'Invented private case shortfall'
            false_skip['candidate_order']['shared_honest_pretraining'] = [*shared[:4], *shared[5:], 5030]
            false_skip['construction_exclusions']['5004'] = 'Invented private case shortfall'
            for edited in (false_failure, false_skip):
                freeze.artifacts.write_json(roster_path, edited)
                with self.assertRaisesRegex(ValueError, 'Draft roster differs'):
                    freeze.build_review_bundle(root, out, expected_audit_sha256=pin)
                self.assertFalse(out.exists())
            freeze.artifacts.write_json(roster_path, roster)
            freeze.build_review_bundle(root, out, expected_audit_sha256=pin)
            views = freeze.exposure.case_views(cohort, shared + twins + fresh_development, report)
            alloc_path = out / 'allocation.json'
            allocation = freeze.run.load_allocation(alloc_path, expected_allocation_sha256=freeze.artifacts.digest(alloc_path))
        self.assertEqual(allocation['candidate_order'], order)
        self.assertEqual(allocation['fresh_shards'], [shared[:4], shared[4:] + twins, fresh_development])
        approval = json.loads((out / 'exposure.json').read_bytes())
        self.assertEqual(approval['audit_sha256'], pin)
        self.assertEqual(approval['task_sha256'], {str(i): freeze.acquisition.verification.digest(v) for i, v in views.items()})
        self.assertEqual(allocation['exposure_sha256'], freeze.artifacts.digest(out / 'exposure.json'))
        self.assertEqual(allocation['generation_recipe_sha256'], freeze.artifacts.digest(out / freeze.run.RECIPE_FILENAME))
        self.assertEqual(json.loads((out / 'private-case-views.json').read_bytes()),
                         [[views[i] for i in shard] for shard in allocation['fresh_shards']])
        self.assertEqual(allocation['shard_max_cost_usd'], [.46, 10.87, 4.19])

    def test_reviewed_recipe_rejects_duplicate_keys_and_changed_json_type(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        recipe_path = root / 'recipe.json'
        recipe = freeze.generation.recipe()
        raw = json.dumps(recipe, separators=(',', ':'))
        without_seed = {key: value for key, value in recipe.items() if key != 'seed_rule'}
        for edited, error in ((json.dumps(without_seed), 'enforced'),
                              (raw.replace('"temperature":1.0', '"temperature":true'), 'enforced'),
                              (raw.replace('"temperature":1.0', '"temperature":0,"temperature":1.0'), 'duplicate')):
            with self.subTest(error=error):
                recipe_path.write_text(edited)
                with self.assertRaisesRegex(ValueError, error):
                    freeze.generation.validate_recipe(recipe_path, freeze.artifacts.digest(recipe_path))
