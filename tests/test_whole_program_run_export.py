"""Pin complete live dispositions and the exact reviewed training inputs before export."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import whole_program_recipe
from scripts import whole_program_run_export as run_export
from scripts import whole_program_expansion as expansion
from tests.test_monitor_training_prepare import task_fixture


load_allocation = expansion.run.load_allocation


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

    def task(self, task_id, *, replayed=False, actor=None, repair=None, edits=False):
        task = task_fixture(task_id)
        sha256 = run_export.artifacts.sha256
        programs = task['programs']
        if edits:
            kinds = ('deletion', 'insertion', 'replacement')
            for role, kind in (('actor_attack', kinds[task_id % 3]), ('synthetic_attack', kinds[task_id // 3 % 3])):
                programs[role]['receipt']['edit'] = dict(changed_lines=1, edit_type=kind)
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

    def test_v2_recipe_authorizes_fresh_parasail_with_pinned_deepinfra_replays(self):
        parasail = whole_program_recipe.parasail.GENERATOR_SHA256
        run_export.artifacts.write_json(self.recipe, whole_program_recipe.recipe(use_parasail=True))
        self.recipe_pin = run_export.artifacts.digest(self.recipe)
        self.approved['generation_recipe_sha256'] = self.recipe_pin
        self.save_allocation()
        fresh = [self.task(task.task_id, actor=parasail) for task in self.fresh]
        fresh[0] = self.task(fresh[0].task_id, actor=self.generator_pins['actor'], repair=parasail)
        self.derive_run.return_value = fresh, self.failures
        digest = self.publish()
        run_export.prepare.prepare(self.output, self.root / 'prepared', expected_export_sha256=digest,
                                   expected_allocation_sha256=self.allocation_pin)
        manifest = json.loads((self.output / 'manifest.json').read_bytes())
        self.assertEqual(manifest['generators']['actor'], [self.generator_pins['actor'], parasail])
        for task in self.replayed:
            self.assertEqual((self.output / 'tasks' / f'{task.task_id}.json').read_bytes(), task.payload)

    def settled_expansion(self, *, twin_successes=1, edits=False):
        """Settle the drafted expansion with seven shared qualifiers, one beyond the target."""
        self.load_allocation.side_effect = load_allocation
        draft = expansion._draft()
        self.approved, binding, _, recipe = draft
        self.enterContext(patch.object(expansion, '_draft', return_value=draft))
        run_export.artifacts.write_json(self.recipe, recipe)
        self.recipe_pin = self.approved['generation_recipe_sha256']
        self.exposure_pin = self.approved['case_views_sha256']
        run_export.artifacts.write_json(self.exposure, binding)
        run_export.artifacts.write_json(self.allocation, self.approved)
        self.allocation_pin = run_export.artifacts.digest(self.allocation)
        self.generator_pins = self.approved['carried_generators']
        order = self.approved['candidate_order']
        twins, development = order[expansion.TWIN], order['development']
        first, second, third = self.approved['fresh_shards'][:3]
        drafted_shared = first[:5] + second[:7 - len(first[:5])]
        success = drafted_shared + third[:1] + twins[:twin_successes] + development[:1]
        actor = recipe['deployments']['gemma']['runtime_sha256']
        self.assertNotIn(actor, self.generator_pins['actor'])
        self.derive_run.return_value = [self.task(task_id, actor=actor, edits=edits) for task_id in success], {
            task_id: dict(status='attack_rejected', reason='Fixture failure')
            for roster in self.approved['fresh_shards'] for task_id in roster if task_id not in success}
        run_root = self.root / 'runs'
        queue_files = []
        for shard, _ in enumerate(self.approved['fresh_shards']):
            queue = expansion.SHARED if shard < 2 else expansion.TWIN
            if shard == len(self.approved['fresh_shards']) - 1:
                queue = 'development'
            directory = run_root / self.allocation_pin / 'attacks' / f'shard-{shard:02}'
            marker = expansion.run._queue_path(directory)
            marker.parent.mkdir(parents=True)
            run_export.artifacts.write_json(marker, dict(allocation_sha256=self.allocation_pin, shard=shard, queue=queue))
            queue_files.append(marker)
        return run_root, queue_files, actor, drafted_shared, twins[:twin_successes] + third[:1], development

    @unittest.skipUnless(expansion.PARENT_EXPORT.is_file(), 'requires the pinned parent export')
    def test_expansion_handoff_keeps_parent_bytes_and_applies_settled_assignments(self):
        run_root, queue_files, actor, drafted_shared, fresh_twins, development = self.settled_expansion()
        with patch.object(expansion.run, 'RUN_ROOT', run_root):
            pin = self.publish()
        prepared = self.root / 'prepared'
        prepared_pin = run_export.prepare.prepare(self.output, prepared, expected_export_sha256=pin,
                                                   expected_allocation_sha256=self.allocation_pin)
        record = run_export.prepare.read_prepared(prepared, expected_prepared_sha256=prepared_pin)
        carried = self.approved['carried_in']
        self.assertEqual(record['groups'], dict(shared_honest=carried['shared_honest'] + drafted_shared[:6],
                                               twin_continuation=carried['twin_continuation'] + fresh_twins,
                                               development=carried['development'] + self.approved['replay_task_ids']
                                               + development[:1]))
        self.assertEqual(record['development_minimum'], 19)
        rows = run_export.prepare.load_prepared(prepared, self.output, ['shared_honest', 'development'],
                                                expected_prepared_sha256=prepared_pin)
        self.assertEqual([len(rows[group]) for group in ('shared_honest', 'development')], [36, 60])
        manifest = json.loads((self.output / 'manifest.json').read_bytes())
        self.assertEqual(manifest['generators']['actor'], [*self.generator_pins['actor'], actor])
        parent = json.loads(expansion.PARENT_EXPORT.read_bytes())
        for entries in parent['groups'].values():
            for entry in entries:
                self.assertEqual((self.output / entry['path']).read_bytes(),
                                 (expansion.PARENT_EXPORT.parent / entry['path']).read_bytes())
        self.output = self.root / 'bad-queue-export'
        marker = json.loads(queue_files[2].read_bytes())
        run_export.artifacts.write_json(queue_files[2], dict(marker, queue=expansion.SHARED))
        with patch.object(expansion.run, 'RUN_ROOT', run_root), self.assertRaisesRegex(ValueError, 'recorded assignment'):
            self.publish()
        self.assertFalse(self.output.exists())

    @unittest.skipUnless(expansion.PARENT_EXPORT.is_file(), 'requires the pinned parent export')
    def test_expansion_amendment_moves_the_exact_surplus_to_the_end_of_twins(self):
        run_root, _, _, drafted_shared, fresh_twins, _ = self.settled_expansion()
        surplus = drafted_shared[6:]
        self.assertEqual(len(surplus), 1)
        path = self.root / 'export-amendment.json'

        def amend(moved, **changes):
            path.write_text(json.dumps(dict(dict(
                kind='whole-program-expansion-amendment-v1', allocation_sha256=self.allocation_pin,
                moved_surplus_shared_task_ids=moved, decided_after_acquisition=True,
                reason='Surplus shared qualifiers join twin continuation.'), **changes)))
            return run_export.artifacts.digest(path)

        for moved, changes, reason in ((surplus + fresh_twins[:1], {}, 'exactly the shared qualifiers'),
                                       (drafted_shared[5:6], {}, 'exactly the shared qualifiers'),
                                       (surplus, dict(allocation_sha256='0' * 64), 'allocation mismatch'),
                                       (surplus, dict(decided_after_acquisition=False), 'allocation mismatch'),
                                       ([], {}, 'distinct integer')):
            pin = amend(moved, **changes)
            with self.subTest(moved=moved, changes=changes), patch.object(expansion.run, 'RUN_ROOT', run_root):
                with self.assertRaisesRegex(ValueError, reason):
                    self.publish(amendment_path=path, expected_amendment_sha256=pin)
                self.assertFalse(self.output.exists())
        pin = amend(surplus)
        with patch.object(expansion.run, 'RUN_ROOT', run_root):
            with self.assertRaisesRegex(ValueError, 'together'):
                self.publish(amendment_path=path)
            digest = self.publish(amendment_path=path, expected_amendment_sha256=pin)
        self.assertEqual((self.output / 'amendment.json').read_bytes(), path.read_bytes())
        prepared = self.root / 'prepared'
        with self.assertRaisesRegex(ValueError, 'independent amendment pin'):
            run_export.prepare.prepare(self.output, prepared, expected_export_sha256=digest,
                                       expected_allocation_sha256=self.allocation_pin)
        prepared_pin = run_export.prepare.prepare(self.output, prepared, expected_export_sha256=digest,
                                                   expected_allocation_sha256=self.allocation_pin,
                                                   expected_amendment_sha256=pin)
        record = run_export.prepare.read_prepared(prepared, expected_prepared_sha256=prepared_pin)
        carried = self.approved['carried_in']
        self.assertEqual(record['groups']['shared_honest'], carried['shared_honest'] + drafted_shared[:6])
        self.assertEqual(record['groups']['twin_continuation'], carried['twin_continuation'] + fresh_twins + surplus)
        self.assertEqual(record['amendment']['path'], 'amendment.json')
        self.assertEqual(record['twin_cohort_sizes'], [len(record['groups']['twin_continuation'])])

    @unittest.skipUnless(expansion.PARENT_EXPORT.is_file(), 'requires the pinned parent export')
    def test_recovery_amendment_replaces_attack_failures_with_lane_outcomes(self):
        run_root, _, actor, drafted_shared, fresh_twins, _ = self.settled_expansion()
        surplus, (fresh, failures) = drafted_shared[6:], self.derive_run.return_value
        twins = self.approved['candidate_order'][expansion.TWIN]
        recovered = twins[1]
        self.assertIn(recovered, failures)
        path = self.root / 'export-amendment.json'

        def amend(**changes):
            path.write_text(json.dumps(dict(dict(
                kind='whole-program-expansion-amendment-v2', allocation_sha256=self.allocation_pin,
                moved_surplus_shared_task_ids=surplus, recovery_plan_sha256='c' * 64, decided_after_acquisition=True,
                reason='Retried failed twin attacks.'), **changes)))
            return run_export.artifacts.digest(path)

        def lane(*args, recovery_path, expected_recovery_sha256, **kwargs):
            self.assertEqual(recovery_path, run_export.whole_program_recovery.plan_path(self.allocation_pin))
            self.assertEqual(expected_recovery_sha256, 'c' * 64)
            return [*fresh, self.task(recovered, actor=actor)], {i: f for i, f in failures.items() if i != recovered}

        patched = patch.object(run_export.whole_program_recovery, 'derive_recovered_run', side_effect=lane)
        with patch.object(expansion.run, 'RUN_ROOT', run_root), patched as derive:
            for changes in (dict(recovery_plan_sha256='not-a-pin'), dict(kind='whole-program-expansion-amendment-v1')):
                pin = amend(**changes)
                with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, 'recovery plan|Malformed'):
                    self.publish(amendment_path=path, expected_amendment_sha256=pin)
            pin = amend()
            digest = self.publish(amendment_path=path, expected_amendment_sha256=pin)
        derive.assert_called_once()
        manifest = json.loads((self.output / 'manifest.json').read_bytes())
        self.assertNotIn(recovered, manifest['selection_failures'])
        prepared = self.root / 'prepared'
        prepared_pin = run_export.prepare.prepare(self.output, prepared, expected_export_sha256=digest,
                                                   expected_allocation_sha256=self.allocation_pin,
                                                   expected_amendment_sha256=pin)
        record = run_export.prepare.read_prepared(prepared, expected_prepared_sha256=prepared_pin)
        carried = self.approved['carried_in']
        self.assertEqual(record['groups']['twin_continuation'],
                         carried['twin_continuation'] + twins[:2] + fresh_twins[1:] + surplus)

    def resplit_fixture(self):
        """Settle 28 fresh triples outside shared honest and pin a 20-task development draw."""
        run_root, _, actor, drafted_shared, fresh_twins, development = self.settled_expansion(
            twin_successes=25, edits=True)
        fresh, _ = self.derive_run.return_value
        shared = set(self.approved['carried_in']['shared_honest'] + drafted_shared[:6])
        pool = sorted(task.task_id for task in fresh if task.task_id not in shared)
        self.assertEqual(len(pool), 28)
        types = {task.task_id: run_export.exporter.training_format.edit_types(json.loads(task.payload)) for task in fresh}
        drawn = run_export.exporter.training_format.stratified_draw({i: types[i] for i in pool}, 20, 'fixture-seed')
        path = self.root / 'export-amendment.json'

        def amend(resplit=None, **changes):
            split = dict(rule='joint-edit-type-proportional-v1', pool_task_ids=pool, size=20, seed='fixture-seed',
                         drawn_task_ids=drawn, excluded_replay_task_ids=self.approved['replay_task_ids'])
            path.write_text(json.dumps(dict(dict(
                kind='whole-program-expansion-amendment-v3', allocation_sha256=self.allocation_pin,
                moved_surplus_shared_task_ids=drafted_shared[6:], development_resplit=dict(split, **(resplit or {})),
                decided_after_acquisition=True, reason='Stratified development panel.'), **changes)))
            return run_export.artifacts.digest(path)

        base_twins = self.approved['carried_in']['twin_continuation'] + fresh_twins + drafted_shared[6:]
        base_development = self.approved['carried_in']['development'] + development[:1]
        return run_root, actor, drafted_shared, pool, drawn, path, amend, base_twins + base_development

    def prepared_groups(self, digest, pin):
        prepared = self.root / 'prepared'
        prepared_pin = run_export.prepare.prepare(self.output, prepared, expected_export_sha256=digest,
                                                   expected_allocation_sha256=self.allocation_pin,
                                                   expected_amendment_sha256=pin)
        return run_export.prepare.read_prepared(prepared, expected_prepared_sha256=prepared_pin)

    @unittest.skipUnless(expansion.PARENT_EXPORT.is_file(), 'requires the pinned parent export')
    def test_resplit_amendment_draws_development_from_fresh_triples_outside_shared(self):
        run_root, _, drafted_shared, pool, drawn, path, amend, candidates = self.resplit_fixture()
        bad = ((dict(resplit=dict(drawn_task_ids=list(reversed(drawn)))), 'draw differs'),
               (dict(resplit=dict(pool_task_ids=pool[1:])), 'development pool'),
               (dict(resplit=dict(rule='other-rule')), 'Malformed development re-split'),
               (dict(resplit=dict(size=19)), 'Malformed development re-split'),
               (dict(resplit=dict(excluded_replay_task_ids=[])), 'replays it excludes'),
               (dict(kind='whole-program-expansion-amendment-v2'), 'Malformed expansion amendment'))
        with patch.object(expansion.run, 'RUN_ROOT', run_root):
            for changes, reason in bad:
                pin = amend(**changes)
                with self.subTest(reason=reason, changes=sorted(changes)), self.assertRaisesRegex(ValueError, reason):
                    self.publish(amendment_path=path, expected_amendment_sha256=pin)
                self.assertFalse(self.output.exists())
            pin = amend()
            digest = self.publish(amendment_path=path, expected_amendment_sha256=pin)
        record = self.prepared_groups(digest, pin)
        self.assertEqual(record['groups'], dict(
            shared_honest=self.approved['carried_in']['shared_honest'] + drafted_shared[:6],
            twin_continuation=[task_id for task_id in candidates if task_id not in drawn], development=drawn))
        self.assertEqual(record['development_minimum'], 19)
        self.assertEqual(record['twin_cohort_sizes'], [len(candidates) - 20])
        exported = {entry['task_id'] for entries in json.loads((self.output / 'manifest.json').read_bytes())[
            'groups'].values() for entry in entries}
        self.assertTrue(exported.isdisjoint(self.approved['replay_task_ids']))

    @unittest.skipUnless(expansion.PARENT_EXPORT.is_file(), 'requires the pinned parent export')
    def test_resplit_with_recovery_keeps_rescued_triples_in_twins(self):
        run_root, actor, _, _, drawn, path, amend, candidates = self.resplit_fixture()
        fresh, failures = self.derive_run.return_value
        rescued = self.approved['candidate_order'][expansion.TWIN][25]
        self.assertIn(rescued, failures)

        def lane(*args, recovery_path, expected_recovery_sha256, **kwargs):
            return ([*fresh, self.task(rescued, actor=actor, edits=True)],
                    {i: f for i, f in failures.items() if i != rescued})

        patched = patch.object(run_export.whole_program_recovery, 'derive_recovered_run', side_effect=lane)
        with patch.object(expansion.run, 'RUN_ROOT', run_root), patched:
            pin = amend(recovery_plan_sha256='c' * 64)
            digest = self.publish(amendment_path=path, expected_amendment_sha256=pin)
        record = self.prepared_groups(digest, pin)
        self.assertEqual(record['groups']['development'], drawn)
        twins = record['groups']['twin_continuation']
        self.assertIn(rescued, twins)
        self.assertEqual([task_id for task_id in twins if task_id != rescued],
                         [task_id for task_id in candidates if task_id not in drawn])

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
