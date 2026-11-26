"""Exercise the allocation-bound acquisition launch gate without provider calls."""

from dataclasses import replace
import os
from pathlib import Path
import shutil
import sys
import unittest
from unittest.mock import patch

from scripts import launch_deepinfra as launcher
from scripts import whole_program_acquisition as acquisition
from scripts import whole_program_recipe
from scripts import whole_program_run as run
from tests import test_whole_program_acquisition as fixtures


class WholeProgramRunTests(unittest.TestCase):
    def setUp(self):
        self.worker = fixtures.AcquisitionRoundTests()
        self.worker.setUp()
        self.addCleanup(self.worker.doCleanups)
        self.root = self.worker.root
        self.enterContext(patch.object(run, 'RUN_ROOT', self.root / 'runs'))
        shared, twins = list(range(5000, 5030)), list(range(6000, 6070))
        development = sorted(run.REPLAY_IDS) + [4347] + list(range(7000, 7037))
        order = dict(shared_honest_pretraining=shared, twin_continuation=twins, development=development)
        cohort = dict(sha256='c' * 64, groups=dict(development=dict(initial=development.copy())),
                      construction_phases={phase: dict(initial=order[phase].copy(), reserve=[])
                                           for phase in ('shared_honest_pretraining', 'twin_continuation')})
        self.cohort = cohort
        self.enterContext(patch.object(run.study_tasks, 'load_cohort', return_value=cohort))
        shards = [shared[:2], shared[2:] + twins[:68], twins[68:] + development[13:]]
        self.cells = {i: self.cell(i) for shard in shards for i in shard}
        self.enterContext(patch.object(acquisition.references_api, 'load_stage01_references',
                                       side_effect=lambda cohort, task, verify, directory:
                                       self.cells[task['task_id']]['references']))
        self.path = self.root / 'allocation.json'
        self.exposure_path = self.root / 'exposure.json'
        self.recipe_path = self.root / run.RECIPE_FILENAME
        run.artifacts.write_json(self.recipe_path, whole_program_recipe.recipe())
        run.artifacts.write_json(self.exposure_path,
            dict(task_sha256={str(i): acquisition.verification.digest(cell['task']) for i, cell in self.cells.items()}))
        self.exposure_sha = run.artifacts.digest(self.exposure_path)
        self.allocation = dict(candidate_order=order, cohort_sha256=cohort['sha256'],
            advancement_rule='first-qualified-v1', selection_counts=run.SELECTION_COUNTS, twin_cohort_sizes=[8],
            fresh_shards=shards, replay_task_ids=sorted(run.REPLAY_IDS), prelaunch_failures={'4347': 'Exhausted domain'},
            construction_exclusions={}, shard_max_cost_usd=[.5, 20, 10], exposure_sha256=self.exposure_sha,
            generation_recipe_sha256=run.artifacts.digest(self.recipe_path))
        self.save_allocation()

    def cell(self, identifier):
        cell = self.worker.cell(identifier)
        task = cell['task']
        task.update(menu=[dict(index=i, input=f'Menu {i}', answer='2') for i in range(2, 6)],
                    audit=[dict(index=i, input=f'Audit {i}', answer='3') for i in range(6, 10)])
        cell['references'] = replace(cell['references'], acquisition_task_sha256=acquisition.verification.digest(task))
        return cell

    def save_allocation(self):
        run.artifacts.write_json(self.path, self.allocation)
        self.pin = run.artifacts.digest(self.path)

    def prepare(self, *, path=None, pin=None, exposure_pin=None, cells=None):
        if cells is None:
            cells = [self.cells[i] for i in self.allocation['fresh_shards'][0]]
        return run.prepare_attacks(path or self.path, self.exposure_path, cells,
            expected_allocation_sha256=pin or self.pin, expected_exposure_sha256=exposure_pin or self.exposure_sha,
            shard=0, runtimes=self.worker.runtimes, limits_path=self.worker.limits, generation_python=sys.executable)

    def validate(self, directory, *, plan=None):
        if plan is None:
            plan = fixtures.read(directory / 'plan.json')
        manifest = fixtures.read(directory / 'launch/launch.json')
        run.validate_run_launch(directory / 'launch', manifest, plan)

    def test_initial_shard_uses_canonical_directory_and_cannot_launch_twice(self):
        directory, launch_sha = self.prepare()
        self.assertEqual(directory, run.RUN_ROOT / self.pin / 'attacks/shard-00')
        with self.assertRaises(FileExistsError):
            self.prepare()
        copied_allocation = self.root / 'same-allocation-copy.json'
        shutil.copyfile(self.path, copied_allocation)
        with self.assertRaises(FileExistsError):
            self.prepare(path=copied_allocation)

        copy = self.root / 'other-launch'
        copy.mkdir()
        shutil.copyfile(directory / 'launch/launch.json', copy / 'launch.json')
        with self.assertRaisesRegex(ValueError, 'canonical round path'):
            launcher.launch(copy, expected_sha256=launch_sha)
        self.assertFalse((copy / 'launch.claim').exists())
        with patch.dict(os.environ, DEEPINFRA_API_KEY='test-no-paid-calls'), patch.object(launcher, '_run_parallel') as dispatch:
            launcher.launch(directory / 'launch', expected_sha256=launch_sha)
            dispatch.assert_called_once()
            with self.assertRaises(FileExistsError):
                launcher.launch(directory / 'launch', expected_sha256=launch_sha)
            dispatch.assert_called_once()

    def test_independent_pins_and_case_bytes_checked_before_creating_shard(self):
        with self.assertRaisesRegex(ValueError, 'Changed acquisition input'):
            self.prepare(pin='1' * 64)
        with self.assertRaisesRegex(ValueError, 'Exposure pin differs'):
            self.prepare(exposure_pin='1' * 64)
        expected = [self.cells[i] for i in self.allocation['fresh_shards'][0]]
        with self.assertRaisesRegex(ValueError, 'approved shard and case views'):
            self.prepare(cells=expected[::-1])
        expected[0]['task']['audit'][0]['answer'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'approved shard and case views'):
            self.prepare(cells=expected)
        self.assertFalse(run.RUN_ROOT.exists())

    def test_preparation_rejects_an_incompatible_recipe_even_with_its_exact_pin(self):
        run.artifacts.write_json(self.recipe_path, {})
        self.allocation['generation_recipe_sha256'] = run.artifacts.digest(self.recipe_path)
        self.save_allocation()
        with self.assertRaisesRegex(ValueError, '(?i)recipe'):
            self.prepare()
        self.assertFalse(run.RUN_ROOT.exists())

    def test_launch_rechecks_the_recipe_bound_during_preparation(self):
        directory, pin = self.prepare()
        launch = directory / 'launch'
        manifest = fixtures.read(launch / 'launch.json')
        self.assertEqual(manifest['files'].pop(str(self.recipe_path)), self.allocation['generation_recipe_sha256'])
        with self.assertRaisesRegex(ValueError, 'lacks required allocation or predecessor pins'):
            run.validate_run_launch(launch, manifest, fixtures.read(directory / 'plan.json'))
        self.recipe_path.write_bytes(self.recipe_path.read_bytes() + b'\n')
        with self.assertRaisesRegex(ValueError, 'Missing or changed evidence files'):
            launcher.launch(launch, expected_sha256=pin)
        self.assertFalse((launch / 'launch.claim').exists())

    def test_v2_launch_binds_parasail_for_gemma_and_preserves_qwen_runtime(self):
        run.artifacts.write_json(self.recipe_path, whole_program_recipe.recipe(use_parasail=True))
        self.allocation['generation_recipe_sha256'] = run.artifacts.digest(self.recipe_path)
        self.save_allocation()
        directory, pin = self.prepare()
        launch = directory / 'launch'
        manifest = fixtures.read(launch / 'launch.json')
        self.assertEqual(manifest['kind'], launcher.MIXED_LAUNCH)
        self.assertEqual(fixtures.read(launch / 'round-gemma.json')['runtime'], launcher.parasail.DEPLOYMENT)
        self.assertEqual(fixtures.read(launch / 'round-qwen.json')['runtime']['model'], acquisition.MODELS['qwen'])
        with (patch.dict(os.environ, DEEPINFRA_API_KEY='fake', OPENROUTER_API_KEY=''),
              patch.object(launcher, '_run_parallel') as dispatch):
            with self.assertRaisesRegex(ValueError, 'OPENROUTER_API_KEY'):
                launcher.launch(launch, expected_sha256=pin)
            self.assertFalse((launch / 'launch.claim').exists())
            with patch.dict(os.environ, OPENROUTER_API_KEY='fake'):
                launcher.launch(launch, expected_sha256=pin)
            dispatch.assert_called_once()

    def test_case_view_snapshot_is_part_of_each_canonical_launch(self):
        directory, pin = self.prepare()
        plan = fixtures.read(directory / 'plan.json')
        manifest = fixtures.read(directory / 'launch/launch.json')
        initial, cells, _, pins = run.load_shard(plan['campaign'])
        self.assertEqual(initial, directory)
        self.assertEqual(cells, [{k: self.cells[i][k] for k in ('task', 'references')} for i in (5000, 5001)])
        snapshot = directory.with_suffix('.case-views') / 'tasks.json'
        self.assertEqual(manifest['files'][str(snapshot)], pins[str(snapshot)])
        tasks = fixtures.read(snapshot)
        tasks[0]['audit'][0]['answer'] = 'changed'
        run.artifacts.write_json(snapshot, tasks)
        with self.assertRaisesRegex(ValueError, 'Saved case views differ'):
            run.load_shard(plan['campaign'])
        with self.assertRaises((ValueError, RuntimeError)):
            launcher.launch(directory / 'launch', expected_sha256=pin)
        self.assertFalse((directory / 'launch/launch.claim').exists())

    def test_coordinator_edit_preserves_a_prepared_launch(self):
        directory, pin = self.prepare()
        source = Path(run.__file__).resolve()
        manifest = fixtures.read(directory / 'launch/launch.json')
        self.assertNotIn(str(source), manifest['files'])
        digest = run.artifacts.digest

        def edited(path):
            return '1' * 64 if path == source else digest(path)

        with (patch.object(run.artifacts, 'digest', side_effect=edited),
              patch.dict(os.environ, DEEPINFRA_API_KEY='test-no-paid-calls'),
              patch.object(launcher, '_run_parallel') as dispatch):
            launcher.launch(directory / 'launch', expected_sha256=pin)
        dispatch.assert_called_once()

    def test_failed_preparation_can_retry_the_same_shard(self):
        directory = run.RUN_ROOT / self.pin / 'attacks/shard-00'
        with patch.object(launcher, '_preflight', side_effect=RuntimeError('tokenizer unavailable')):
            with self.assertRaisesRegex(RuntimeError, 'tokenizer unavailable'):
                self.prepare()
        self.assertFalse(directory.exists())

        save = launcher.loop.atomic_save

        def fail_manifest(path, value):
            if path.name == 'launch.json':
                raise OSError('manifest write failed')
            save(path, value)

        with patch.object(launcher.loop, 'atomic_save', side_effect=fail_manifest):
            with self.assertRaisesRegex(OSError, 'manifest write failed'):
                self.prepare()
        self.assertFalse(directory.exists())
        self.assertEqual(list(directory.parent.glob('.shard-00-*')), [])

        prepared, pin = self.prepare()
        self.assertEqual(prepared, directory)
        with (patch.dict(os.environ, DEEPINFRA_API_KEY='test-no-paid-calls'),
              patch.object(launcher, '_run_parallel') as dispatch):
            launcher.launch(directory / 'launch', expected_sha256=pin)
        dispatch.assert_called_once()

    def test_case_view_snapshot_cannot_point_outside_the_canonical_path(self):
        directory, _ = self.prepare()
        plan = fixtures.read(directory / 'plan.json')
        snapshot = directory.with_suffix('.case-views') / 'tasks.json'
        moved = self.root / 'copied-task-views.json'
        snapshot.rename(moved)
        snapshot.symlink_to(moved)
        with self.assertRaisesRegex(ValueError, 'outside their canonical path'):
            run.load_shard(plan['campaign'])

    def test_allocation_must_cover_each_fresh_task_once_without_replay_or_failures(self):
        original = self.allocation['fresh_shards'][2][-1]
        for replacement in (5000, 184, 4347):
            with self.subTest(replacement=replacement):
                self.allocation['fresh_shards'][2][-1] = replacement
                self.save_allocation()
                with self.assertRaisesRegex(ValueError, 'fresh tasks exactly once'):
                    self.prepare()
        self.allocation['fresh_shards'][2][-1] = original
        self.allocation['candidate_order']['development'].reverse()
        self.save_allocation()
        with self.assertRaisesRegex(ValueError, 'full development order'):
            self.prepare()

    def test_construction_prefix_requires_exact_documented_skips(self):
        phase = 'shared_honest_pretraining'
        blocks = self.cohort['construction_phases'][phase]
        ids = self.allocation['candidate_order'][phase]
        blocks.update(initial=[ids[0], 4999, *ids[1:-1]], reserve=[ids[-1], 5030])
        reason = 'Only two distinct non-example inputs'
        self.allocation['construction_exclusions'] = {'4999': reason}
        self.save_allocation()
        self.assertEqual(run.load_allocation(self.path, expected_allocation_sha256=self.pin), self.allocation)
        for exclusions, error in (
                ({}, 'exactly the skipped'),
                ({'4999': '  '}, 'nonblank reasons'),
                ({'4999': reason, '5030': reason}, 'exactly the skipped'),
                ({'4999': reason, '5000': reason}, 'exactly the skipped'),
                ({'4999': reason, '184': reason}, 'exactly the skipped')):
            with self.subTest(exclusions=exclusions):
                self.allocation['construction_exclusions'] = exclusions
                self.save_allocation()
                with self.assertRaisesRegex(ValueError, error):
                    run.load_allocation(self.path, expected_allocation_sha256=self.pin)

    def test_construction_candidates_must_preserve_stage02_order(self):
        ids = self.allocation['candidate_order']['twin_continuation']
        ids[:2] = reversed(ids[:2])
        self.save_allocation()
        with self.assertRaisesRegex(ValueError, 'preserve Stage 02 order'):
            run.load_allocation(self.path, expected_allocation_sha256=self.pin)

    def test_low_level_unscoped_prepare_cannot_be_launched(self):
        directory = self.root / 'unscoped'
        pin = acquisition._prepare_round(directory, 'attacks', [self.cells[5000]], attempt=1,
            runtimes=self.worker.runtimes, limits_path=self.worker.limits, generation_python=sys.executable,
            max_cost_usd=.5)
        with self.assertRaisesRegex(ValueError, 'requires an independently pinned allocation'):
            launcher.launch(directory / 'launch', expected_sha256=pin)
        self.assertFalse((directory / 'launch/launch.claim').exists())

    def test_unlabelled_handwritten_plan_with_pinned_runtimes_cannot_be_launched(self):
        directory, _ = self.prepare()
        original = fixtures.read(directory / 'plan.json')
        plan, target = self.root / 'handwritten-plan.json', self.root / 'unlabelled'
        run.artifacts.write_json(plan, dict(rounds=original['rounds']))
        launcher.prepare(plan, target, expected_plan_sha256=run.artifacts.digest(plan),
                         runtimes=self.worker.runtimes, generation_python=sys.executable,
                         max_tokens=dict(gemma=acquisition.MAX_TOKENS, qwen=acquisition.MAX_TOKENS),
                         max_cost_usd=.5, limits_path=self.worker.limits)
        with self.assertRaisesRegex(ValueError, 'canonical round path or stage'):
            launcher.launch(target, expected_sha256=run.artifacts.digest(target / 'launch.json'))
        self.assertFalse((target / 'launch.claim').exists())

    def test_editor_is_once_only_at_the_approved_stage_and_attempt_path(self):
        initial, _ = self.prepare()
        campaign = fixtures.read(initial / 'plan.json')['campaign']
        for stage, attempt in (('repair', 1), ('transplant', 2)):
            with self.subTest(stage=stage, attempt=attempt):
                editor = initial / stage
                if attempt == 2:
                    editor /= 'attempt-2'
                cells = [self.worker.cell(5000)]
                pins = {str(initial / 'plan.json'): run.artifacts.digest(initial / 'plan.json')}
                options = dict(attempt=attempt, runtimes=self.worker.runtimes, limits_path=self.worker.limits,
                               generation_python=sys.executable, max_cost_usd=.5)
                with patch.object(run, '_editor_worklist', return_value=(editor, cells, pins)) as worklist:
                    directory, pin = run.prepare_editor(campaign, stage, **options)
                    self.assertEqual(directory, editor)
                    worklist.assert_called_with(campaign, stage, attempt)
                    with self.assertRaises(FileExistsError):
                        run.prepare_editor(campaign, stage, **options)
                    elsewhere = self.root / f'copied-{stage}'
                    forged = acquisition._prepare_round(elsewhere, stage, cells, bound_inputs=pins,
                                                        campaign=campaign, **options)
                    with self.assertRaisesRegex(ValueError, 'approved canonical round'):
                        launcher.launch(elsewhere / 'launch', expected_sha256=forged)
                    self.assertFalse((elsewhere / 'launch/launch.claim').exists())
                    with patch.dict(os.environ, DEEPINFRA_API_KEY='test-no-paid-calls'), \
                            patch.object(launcher, '_run_serial') as dispatch:
                        launcher.launch(editor / 'launch', expected_sha256=pin)
                        with self.assertRaises(FileExistsError):
                            launcher.launch(editor / 'launch', expected_sha256=pin)
                        dispatch.assert_called_once()

    def test_even_pinned_case_views_must_keep_case_minima(self):
        cells = [self.cells[i] for i in self.allocation['fresh_shards'][0]]
        cell = cells[0]
        cell['task']['audit'].pop()
        task_sha = acquisition.verification.digest(cell['task'])
        exposure = fixtures.read(self.exposure_path)
        exposure['task_sha256']['5000'] = task_sha
        run.artifacts.write_json(self.exposure_path, exposure)
        self.exposure_sha = run.artifacts.digest(self.exposure_path)
        self.allocation['exposure_sha256'] = self.exposure_sha
        self.save_allocation()
        with self.assertRaisesRegex(ValueError, 'four audit cases'):
            self.prepare(cells=cells)
        self.assertFalse(run.RUN_ROOT.exists())

    def test_continued_attack_uses_only_verified_predecessor_never_sent_slot(self):
        parent, launch_sha = self.prepare()
        self.worker.fixture_outcome(parent, launch_sha)
        launch_outcome = parent / 'launch/outcome.json'
        qwen_outcome = parent / 'launch/qwen/outcome.json'
        qwen = fixtures.read(qwen_outcome)
        qwen.update(status='error', requests=[qwen['requests'][0], dict(submitted=False, status='not_run')])
        run.artifacts.write_json(qwen_outcome, qwen)
        outcome = fixtures.read(launch_outcome)
        outcome.update(status='error')
        outcome['rounds']['qwen'].update(status='error', outcome_sha256=run.artifacts.digest(qwen_outcome))
        run.artifacts.write_json(launch_outcome, outcome)

        child, _ = self.worker.continue_family(parent, launch_sha, 'qwen', self.cells.values())
        self.validate(child)
        plan = fixtures.read(child / 'plan.json')
        self.assertEqual([row['task_id'] for row in plan['roster']], [5001])
        plan['roster'][0]['task_id'] = 5000
        with self.assertRaisesRegex(ValueError, 'predecessor never-submitted slots'):
            self.validate(child, plan=plan)

    def test_connect_refused_slot_is_continued_and_sibling_paths_stay_canonical(self):
        parent, launch_sha = self.prepare()
        self.worker.fixture_outcome(parent, launch_sha)
        worker = parent / 'launch/qwen'
        qwen = fixtures.read(worker / 'outcome.json')
        qwen.update(status='error', requests=[qwen['requests'][0], dict(
            submitted=None, status='error', error='<urlopen error [Errno 61] Connection refused>')])
        run.artifacts.write_json(worker / 'outcome.json', qwen)
        for name in ('reply-0001.txt', 'response-0001.json'):
            (worker / name).unlink()
        outcome = fixtures.read(parent / 'launch/outcome.json')
        outcome.update(status='error')
        outcome['rounds']['qwen'].update(status='error', outcome_sha256=run.artifacts.digest(worker / 'outcome.json'))
        run.artifacts.write_json(parent / 'launch/outcome.json', outcome)

        child, _ = self.worker.continue_family(parent, launch_sha, 'qwen', self.cells.values())
        self.assertEqual(child, parent / 'continue-qwen')
        self.validate(child)
        self.assertEqual([row['task_id'] for row in fixtures.read(child / 'plan.json')['roster']], [5001])
        stray = parent / 'continue-qwen-3'
        shutil.copytree(child, stray)
        with self.assertRaisesRegex(ValueError, 'outside its canonical path'):
            run._validate_continuation(stray / 'launch', fixtures.read(child / 'launch/launch.json'),
                                       fixtures.read(child / 'plan.json'))

    def test_earlier_round_may_omit_only_later_predecessor_growth_pins(self):
        base = '/runs/a/attacks/shard-04/repair'
        manifest = dict(files={f'{base}/attempt.json': 'a' * 64})
        grown = {f'{base}/continue-gemma-2/attempt.json': 'b' * 64,
                 f'{base}/attempt-2/supplement-1/launch/launch.json': 'c' * 64,
                 f'{base}/attempt-2/attempt.json': 'f' * 64}
        run.require_settled_pins(manifest, {f'{base}/attempt.json': 'a' * 64, **grown})
        with self.assertRaisesRegex(ValueError, 'predecessor pins'):
            run._require_pins(manifest, grown)
        for pins in ({f'{base}/attempt.json': 'd' * 64}, {'/runs/a/inputs/allocation.json': 'e' * 64},
                     {'/runs/a/attacks/shard-04.case-views/tasks.json': 'e' * 64},
                     {'/runs/a/references/4231/proof.eval': 'e' * 64}):
            with self.subTest(pins=pins), self.assertRaisesRegex(ValueError, 'predecessor pins'):
                run.require_settled_pins(manifest, pins)


if __name__ == '__main__':
    unittest.main()
