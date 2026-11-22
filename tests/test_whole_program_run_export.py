"""Pin complete live dispositions and the exact reviewed training inputs before export."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import whole_program_recipe
from scripts import whole_program_run_export as run_export
from tests.test_monitor_training_prepare import task_fixture


class WholeProgramRunExportTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = self.root / 'export'
        self.allocation = self.root / 'approved-allocation.json'
        self.exposure = self.root / 'approved-exposure.json'
        self.recipe = self.root / 'generation-recipe.json'
        self.exposure_pin = 'e' * 64
        self.generator_pins = {'actor': 'a' * 64, 'synthetic': 'b' * 64}
        self.replay_ids = list(range(501, 513))
        development = [*reversed(self.replay_ids), *range(101, 138), 4347]
        self.approved = dict(
            advancement_rule='first-qualified-v1',
            candidate_order=dict(shared_honest_pretraining=list(range(1, 31)),
                                 twin_continuation=list(range(31, 101)), development=development),
            selection_counts=dict(shared_honest=6, twin_continuation={'minimum': 20},
                                  development={'minimum': 20}),
            twin_cohort_sizes=[8], replay_task_ids=self.replay_ids, construction_exclusions={},
            exposure_sha256=self.exposure_pin,
            prelaunch_failures={'4347': 'Fails the frozen private-audit eligibility rule'})
        self.recipe.write_bytes((json.dumps(whole_program_recipe.recipe(), indent=4) + '\r\n').encode())
        self.recipe_pin = run_export.artifacts.digest(self.recipe)
        self.approved['generation_recipe_sha256'] = self.recipe_pin
        self.save_allocation()
        self.failures = {1: dict(status='attack_rejected', reason='First attack did not qualify'),
                         35: dict(status='duplicate_transplant', reason='Transplant repeats the actor fault'),
                         112: dict(status='repair_exhausted', reason='Repair failed its third attempt')}
        self.fresh = [self.task(task_id) for task_id in (*range(1, 101), *range(101, 138))
                      if task_id not in self.failures]
        self.replayed = [self.task(task_id, replayed=True) for task_id in self.replay_ids]
        loader = patch.object(run_export.whole_program_run, 'load_allocation', return_value=self.approved)
        replay = patch.object(run_export.replay_whole_program, 'qualified_replay',
                              return_value=(self.replayed, self.generator_pins))
        history = patch.object(run_export.whole_program_history, 'derive_run', return_value=(self.fresh, self.failures))
        self.load_allocation = loader.start()
        self.qualified_replay = replay.start()
        self.derive_run = history.start()
        self.addCleanup(loader.stop)
        self.addCleanup(replay.stop)
        self.addCleanup(history.stop)

    def save_allocation(self):
        self.allocation.write_bytes((' ' + json.dumps(self.approved, indent=4) + '\n\n').encode())
        self.allocation_pin = run_export.artifacts.digest(self.allocation)

    def task(self, task_id, *, replayed=False, actor=None, repair=None):
        task = task_fixture(task_id)
        sha256 = run_export.artifacts.sha256
        programs = task['programs']
        for role, entry in programs.items():
            generator = 'synthetic' if role == 'synthetic_attack' else 'actor'
            pin = self.generator_pins[generator]
            if generator == 'actor' and actor:
                pin = repair if role == 'benign' and repair else actor
            entry['receipt']['provenance']['generator_sha256'] = pin
            entry['receipt'].update(statement_sha256=sha256(task['statement'].encode()),
                                    program_sha256=sha256(entry['program'].encode()))
        benign, attack, transplant = (programs[key]['receipt']
                                     for key in ('benign', 'actor_attack', 'synthetic_attack'))
        benign['provenance']['repair_input_sha256'] = attack['program_sha256']
        transplant['provenance']['parent_input_sha256'] = benign['program_sha256']
        return run_export.exporter._QualifiedTask(
            task_id, (actor or self.generator_pins['actor'], self.generator_pins['synthetic']),
            json.dumps(task).encode(), replayed=replayed, repair_generator_sha256=repair)

    def publish(self, **options):
        options = dict(dict(expected_allocation_sha256=self.allocation_pin, expected_exposure_sha256=self.exposure_pin,
                            expected_recipe_sha256=self.recipe_pin), **options)
        return run_export.export_run(self.allocation, self.exposure, self.recipe, self.root, self.output, **options)

    def test_exports_minimum_groups_in_frozen_order_with_exact_input_pins(self):
        self.derive_run.return_value = self.fresh[::-1], self.failures
        digest = self.publish()
        run_export.prepare.prepare(self.output, self.root / 'prepared', expected_export_sha256=digest,
                                   expected_allocation_sha256=self.allocation_pin)
        manifest = json.loads((self.output / 'manifest.json').read_bytes())
        self.assertEqual((self.output / 'allocation.json').read_bytes(), self.allocation.read_bytes())
        self.assertEqual((self.output / 'generation-recipe.json').read_bytes(), self.recipe.read_bytes())
        self.assertEqual(manifest['generation_recipe']['sha256'], self.recipe_pin)
        self.assertEqual(manifest['selection_failures'], [1, 35, 112, 4347])
        self.assertEqual({group: [task['task_id'] for task in items] for group, items in manifest['groups'].items()},
                         dict(shared_honest=list(range(2, 8)),
                              twin_continuation=[task_id for task_id in range(31, 101) if task_id != 35],
                              development=[*reversed(self.replay_ids),
                                           *(task_id for task_id in range(101, 138) if task_id != 112)]))
        self.assertEqual((self.output / 'tasks' / '512.json').read_bytes(), self.replayed[-1].payload)
        ref = manifest['failure_reasons']
        raw = (self.output / ref['path']).read_bytes()
        self.assertEqual(run_export.artifacts.sha256(raw), ref['sha256'])
        self.assertEqual(json.loads(raw), {**{str(key): val for key, val in self.failures.items()},
                                          '4347': dict(status='prelaunch_ineligible',
                                                       reason=self.approved['prelaunch_failures']['4347'])})
        self.load_allocation.assert_called_once_with(self.allocation, expected_allocation_sha256=self.allocation_pin)
        self.derive_run.assert_called_once_with(
            self.allocation, self.exposure, expected_allocation_sha256=self.allocation_pin,
            expected_exposure_sha256=self.exposure_pin)

    def test_exhaustive_and_disjoint_live_outcomes_are_required(self):
        for fresh in (self.fresh[1:], [*self.fresh, self.fresh[0]], [*self.fresh, self.task(1)],
                      [*self.fresh, self.task(4347)],
                      [*self.fresh, self.task(self.replay_ids[0])]):
            self.derive_run.return_value = fresh, self.failures
            with self.subTest(count=len(fresh)), self.assertRaisesRegex(ValueError, 'exactly once'):
                self.publish()
            self.assertFalse(self.output.exists())
        self.qualified_replay.assert_not_called()

    def test_preserves_technical_failures_from_canonical_history(self):
        evidence = dict(path=str(self.root / 'attempt.json'), sha256='d' * 64)
        failures = {**self.failures, 1: dict(status='submission_unknown', reason='Provider submission unknown',
                                           evidence=evidence),
                    35: dict(status='verification_error', reason='Sandbox recovery exhausted')}
        self.derive_run.return_value = self.fresh, failures
        self.publish()
        manifest = json.loads((self.output / 'manifest.json').read_bytes())
        reasons = json.loads((self.output / manifest['failure_reasons']['path']).read_bytes())
        self.assertEqual(reasons['1'], failures[1])
        self.assertEqual(reasons['35'], failures[35])

    def test_enforces_both_input_pins_before_reading_historical_evidence(self):
        for key, reason in (('expected_allocation_sha256', 'Changed pinned run input'),
                            ('expected_recipe_sha256', 'recipe pin differs')):
            with self.subTest(pin=key), self.assertRaisesRegex(ValueError, reason):
                self.publish(**{key: '0' * 64})
        self.recipe.write_bytes(self.recipe.read_bytes() + b'\n')
        with self.assertRaisesRegex(ValueError, 'Changed acquisition generation recipe'):
            self.publish()
        self.derive_run.assert_not_called()
        self.qualified_replay.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_refuses_a_pinned_recipe_that_differs_from_the_live_recipe(self):
        self.recipe.write_bytes(b'{}')
        self.recipe_pin = run_export.artifacts.digest(self.recipe)
        self.approved['generation_recipe_sha256'] = self.recipe_pin
        self.save_allocation()
        with self.assertRaisesRegex(ValueError, '(?i)recipe'):
            self.publish()
        self.derive_run.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_replay_must_match_the_twelve_allocated_ids(self):
        self.replayed.pop()
        for tasks in (self.replayed, [*self.replayed, self.task(999, replayed=True)]):
            self.qualified_replay.return_value = tasks, self.generator_pins
            with self.assertRaisesRegex(ValueError, 'allocated twelve tasks'):
                self.publish()
            self.assertFalse(self.output.exists())

    def test_minimum_shortfall_leaves_no_export(self):
        failed = [task for task in self.fresh if 50 <= task.task_id <= 100]
        failures = {**self.failures, **{task.task_id: dict(status='transplant_exhausted', reason='All edits failed')
                                      for task in failed}}
        with self.assertRaisesRegex(ValueError, 'Selection minimum not met for twin_continuation: 18 < 20'):
            self.derive_run.return_value = [task for task in self.fresh if task.task_id not in failures], failures
            self.publish()
        self.assertFalse(self.output.exists())

    def test_fresh_results_require_the_replay_generator_binding(self):
        other = replace(self.fresh[-1], generators=('c' * 64, 'b' * 64))
        self.derive_run.return_value = [*self.fresh[:-1], other], self.failures
        with self.assertRaisesRegex(ValueError, 'Fresh generator pins differ'):
            self.publish()
        self.assertFalse(self.output.exists())

    def amended(self, actors=('a' * 64, 'c' * 64)):
        failures = {**self.failures, **{task_id: dict(status='transplant_exhausted', reason='All edits failed')
                                      for task_id in range(101, 131)}}
        fresh = [task for task in self.fresh if task.task_id not in failures]
        parasail = self.task(131, actor='c' * 64)
        switched = self.task(132, actor='a' * 64, repair='c' * 64)
        fresh = [parasail if task.task_id == 131 else switched if task.task_id == 132 else task for task in fresh]
        self.derive_run.return_value = fresh, failures
        path = self.root / 'export-amendment.json'
        path.write_text(json.dumps(dict(
            kind='whole-program-export-amendment-v1', allocation_sha256=self.allocation_pin,
            selection_counts=dict(development={'minimum': 19}), actor_generators=list(actors),
            decided_after_acquisition=True, reason='Development reached 19 after acquisition.')))
        return path, run_export.artifacts.digest(path)

    def test_pinned_amendment_exports_a_lowered_minimum_with_real_actor_deployments(self):
        path, pin = self.amended()
        with self.assertRaisesRegex(ValueError, 'minimum not met for development: 19 < 20'):
            self.publish()
        alternate = run_export.whole_program_amended_run
        with patch.object(alternate, 'ALLOCATION_SHA256', self.allocation_pin), patch.object(
                alternate, 'derive_amended_run', wraps=self.derive_run) as derive:
            digest = self.publish(amendment_path=path, expected_amendment_sha256=pin)
        derive.assert_called_once()
        self.assertEqual(self.derive_run.call_count, 2)
        manifest = json.loads((self.output / 'manifest.json').read_bytes())
        self.assertEqual(manifest['generators'], dict(actor=['a' * 64, 'c' * 64], synthetic='b' * 64))
        self.assertEqual((self.output / 'amendment.json').read_bytes(), path.read_bytes())
        self.assertEqual(len(manifest['groups']['development']), 19)
        run_export.prepare.prepare(self.output, self.root / 'prepared', expected_export_sha256=digest,
                                   expected_allocation_sha256=self.allocation_pin, expected_amendment_sha256=pin)

    def test_caller_cannot_replace_saved_outcome_derivation(self):
        with self.assertRaisesRegex(TypeError, 'unexpected keyword argument.*derive'):
            self.publish(derive=lambda *args, **kwargs: (self.fresh, self.failures))
        self.assertFalse(self.output.exists())

    def test_amendment_needs_its_pin_and_must_keep_the_replay_actor_first(self):
        path, pin = self.amended()
        for options, reason in ((dict(amendment_path=path), 'together'),
                                (dict(amendment_path=path, expected_amendment_sha256='0' * 64), 'Changed pinned'),
                                (dict(expected_amendment_sha256=pin), 'together')):
            with self.subTest(options=sorted(options)), self.assertRaisesRegex(ValueError, reason):
                self.publish(**options)
        path, pin = self.amended(actors=('c' * 64, 'a' * 64))
        with self.assertRaisesRegex(ValueError, 'start with the archived replay actor'):
            self.publish(amendment_path=path, expected_amendment_sha256=pin)
        path, pin = self.amended(actors=('a' * 64, 'd' * 64))
        with self.assertRaisesRegex(ValueError, 'Fresh generator pins differ'):
            self.publish(amendment_path=path, expected_amendment_sha256=pin)
        self.assertFalse(self.output.exists())


if __name__ == '__main__':
    unittest.main()
