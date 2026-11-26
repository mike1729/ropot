from concurrent.futures import ThreadPoolExecutor
from fcntl import LOCK_NB, flock
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import patch

from scripts import whole_program_history as history
from tests import test_process_whole_program_round as round_fixtures


class CanonicalRoundTests(unittest.TestCase):
    def setUp(self):
        self.fixture = round_fixtures.ProcessRoundTests()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        self.directory = self.fixture.directory
        self.cells = [self.fixture.acquisition.cell(87)]
        self.launch_sha = self.fixture.prepare('attacks', self.cells)

    def settle(self, cells):
        return history._settled_round(self.directory, 'attacks', 1, cells, None, {})

    def test_validated_history_rederives_report_without_running_sandbox(self):
        process = history.processor.process_round
        process(self.directory, self.cells, expected_launch_sha256=self.launch_sha)
        packet = round_fixtures.read(self.directory / 'review' / 'review-packet.json')
        self.fixture.decisions({item['id']: dict(passed=True, reason='Confirmed fixture', fault_family='boundary',
                                                witness_source='named') for item in packet['items']})
        process(self.directory, self.cells, expected_launch_sha256=self.launch_sha)
        sandbox_runs = self.fixture.runner.call_count

        with patch.object(history.processor, 'process_round', wraps=process) as replay:
            rows, accepted = self.settle(self.cells)
            replay.assert_called_once_with(self.directory, self.cells, expected_launch_sha256=self.launch_sha,
                                           reuse_only=True)
        self.assertEqual(set(accepted), {(87, 'actor_attack'), (87, 'donor_attack')})
        attempt_path = self.directory / 'attempt.json'
        self.assertEqual(rows[87, 'actor_attack']['attempt_evidence'],
                         dict(path=str(attempt_path), sha256=history.artifacts.digest(attempt_path)))

        changed = round_fixtures.read(attempt_path)
        changed['rows'][0]['status'] = 'rejected'
        history.artifacts.write_json(attempt_path, changed)
        with self.assertRaisesRegex(ValueError, 'Completed acquisition attempt changed'):
            self.settle(self.cells)
        self.assertEqual(self.fixture.runner.call_count, sandbox_runs)

    def test_canonical_roster_and_request_must_match_before_replaying(self):
        with patch.object(history.processor, 'process_round') as replay:
            with self.assertRaisesRegex(ValueError, 'canonical worklist'):
                self.settle([self.fixture.acquisition.cell(12)])

            plan_path = self.directory / 'plan.json'
            plan = round_fixtures.read(plan_path)
            plan['rounds']['gemma']['requests'][0]['seed'] += 1
            history.artifacts.write_json(plan_path, plan)
            manifest_path = self.directory / 'launch' / 'launch.json'
            manifest = round_fixtures.read(manifest_path)
            manifest['files'][str(plan_path)] = history.artifacts.digest(plan_path)
            history.artifacts.write_json(manifest_path, manifest)

            with self.assertRaisesRegex(ValueError, 'requests differ from their certified inputs'):
                self.settle(self.cells)
            replay.assert_not_called()

    def test_private_witness_excludes_only_affected_cell_from_repair(self):
        cells = [self.fixture.acquisition.cell(task_id) for task_id in (87, 88)]
        cells[0]['actor_attack']['witnesses']['named']['input'] = ' PRIVATE-AUDIT\n'
        good = 88
        attempt_evidence = dict(path='pinned-attempt.json', sha256='a' * 64)
        rows = {(i, role): dict(status='accepted', attempt_evidence=attempt_evidence)
                for i in (87, good) for role in ('actor_attack', 'donor_attack')}
        attacks = {(cell['task']['task_id'], role): cell[role]
                   for cell in cells for role in ('actor_attack', 'donor_attack')}
        repair_rows = {(good, 'benign'): dict(status='rejected', role='benign', attempt_evidence=attempt_evidence)}
        with (patch.object(history.run, 'load_shard', return_value=(self.directory, cells, 1, {})),
              patch.object(history.run, 'recipe_kind', return_value=history.acquisition.parasail.RECIPE_KIND),
              patch.object(history, '_settled_round',
                           side_effect=[(rows, attacks), (rows, attacks), *[(repair_rows, {})] * 3]) as settle):
            _, worklist, _ = history.editor_worklist({}, 'repair', 1)
            self.assertEqual([cell['task']['task_id'] for cell in worklist], [good])
            _, failures = history._trace_shard({})
        self.assertEqual(failures[87]['status'], 'repair_ineligible')
        self.assertEqual(failures[87]['evidence'], attempt_evidence)
        self.assertEqual(failures[good]['status'], 'repair_exhausted')
        for call in settle.call_args_list[-3:]:
            self.assertEqual([cell['task']['task_id'] for cell in call.args[3]], [good])

    def test_overlapping_first_passes_share_sandbox_results_and_review_packet(self):
        root = self.directory.parent / 'runs'
        directory = root / 'allocation' / 'attacks' / 'shard-00'
        self.fixture.directory = directory
        self.fixture.outcome = directory / 'launch' / 'outcome.json'
        pin = self.fixture.prepare('attacks', self.cells)
        sandbox_started, release_sandbox, contender_ready = Event(), Event(), Event()

        def pause_first_check(*args, **kwargs):
            if not sandbox_started.is_set():
                sandbox_started.set()
                self.assertTrue(release_sandbox.wait(timeout=10))
            return self.fixture.native_run(*args, **kwargs)

        def observe_lock(fd, operation):
            try:
                flock(fd, operation | LOCK_NB)
            except BlockingIOError:
                contender_ready.set()
                flock(fd, operation)

        def process():
            return history.processor.process_round(directory, self.cells, expected_launch_sha256=pin)

        with (patch.object(history.run, 'RUN_ROOT', root),
              patch.object(history.processor, 'flock', side_effect=observe_lock),
              patch.object(self.fixture.runner, 'side_effect', pause_first_check),
              ThreadPoolExecutor(max_workers=2) as workers):
            first = workers.submit(process)
            try:
                self.assertTrue(sandbox_started.wait(timeout=5))
                second = workers.submit(process)
                second.add_done_callback(lambda _: contender_ready.set())
                self.assertTrue(contender_ready.wait(timeout=5))
            finally:
                release_sandbox.set()
            pending, _ = second.result(timeout=5)
            self.assertEqual([row['status'] for row in pending['rows']], ['pending_review'] * 2)
            self.assertEqual(first.result(timeout=5), (pending, {}))

        packet = round_fixtures.read(directory / 'review' / 'review-packet.json')
        self.assertEqual(len(packet['items']), 2)
        self.fixture.decisions({item['id']: dict(passed=True, reason='Confirmed fixture', fault_family='boundary',
                                               witness_source='named') for item in packet['items']})
        with patch.object(history.run, 'RUN_ROOT', root):
            report, accepted = process()
        self.assertEqual(report['status'], 'complete')
        self.assertEqual(set(accepted), {(87, 'actor_attack'), (87, 'donor_attack')})
        self.assertEqual(self.fixture.runner.call_count, 4)

    def test_completed_recovery_can_be_read_but_cannot_advance_after_editor_preparation(self):
        root = self.directory.parent / 'runs'
        initial = root / 'allocation' / 'attacks' / 'shard-00'
        self.fixture.directory = initial
        self.fixture.outcome = initial / 'launch' / 'outcome.json'
        self.fixture.failed_checks.add(('87', 'actor_attack', 'named'))
        pin = self.fixture.prepare('attacks', self.cells)
        with patch.object(history.run, 'RUN_ROOT', root):
            process = history.processor.process_round
            process(initial, self.cells, expected_launch_sha256=pin)
            packet = round_fixtures.read(initial / 'review' / 'review-packet.json')
            self.fixture.decisions({item['id']: dict(passed=True, reason='Confirmed fixture', fault_family='boundary',
                                                    witness_source='named') for item in packet['items']})
            process(initial, self.cells, expected_launch_sha256=pin)

            successor = initial / 'repair' / 'launch' / 'launch.json'
            successor.parent.mkdir(parents=True)
            recovered = process(initial, self.cells, expected_launch_sha256=pin, recovery=1)
            self.assertEqual(recovered[0]['rows'][0]['status'], 'verification_error')
            successor.write_text('{}')
            calls = self.fixture.runner.call_count
            with self.assertRaisesRegex(ValueError, 'recovery is closed'):
                process(initial, self.cells, expected_launch_sha256=pin, recovery=2)
            self.assertFalse((initial / 'verification-recovery-2').exists())
            self.assertEqual(process(initial, self.cells, expected_launch_sha256=pin, recovery=1), recovered)
            self.assertEqual(process(initial, self.cells, expected_launch_sha256=pin, reuse_only=True), recovered)
            self.assertEqual(self.fixture.runner.call_count, calls)

    def test_editor_successors_seal_same_stage_retries_and_earlier_stage_continuations(self):
        root = self.directory.parent / 'runs'
        initial = root / 'allocation' / 'attacks' / 'shard-00'
        cases = (
            (initial / 'repair' / 'continue-gemma', initial / 'repair' / 'attempt-2'),
            (initial / 'repair' / 'attempt-2' / 'attempt-3' / 'continue-gemma', initial / 'transplant'),
            (initial / 'transplant' / 'attempt-2' / 'continue-qwen', initial / 'transplant' / 'attempt-2' / 'attempt-3'),
        )
        with (patch.object(history.run, 'RUN_ROOT', root),
              patch.object(history.processor, '_process_round') as process):
            for directory, successor in cases:
                with self.subTest(directory=directory):
                    manifest = successor / 'launch' / 'launch.json'
                    manifest.parent.mkdir(parents=True)
                    manifest.write_text('{}')
                    with self.assertRaisesRegex(ValueError, 'recovery is closed'):
                        history.processor.process_round(directory, self.cells, expected_launch_sha256=self.launch_sha,
                                                        recovery=1)
            process.assert_not_called()


class CanonicalEditorWorklistTests(unittest.TestCase):
    def test_only_rejected_and_unusable_edits_advance_and_stop_at_three(self):
        initial = Path(self.enterContext(TemporaryDirectory())).resolve()
        campaign, pins = dict(shard=2), {}
        cells = [dict(task=dict(task_id=identifier)) for identifier in range(1, 7)]
        saved = initial / 'fixture.eval'
        saved.write_bytes(b'fixture evidence')
        reference = dict(path=str(saved), sha256=history.artifacts.digest(saved))
        payload = dict(programs={role: dict(receipt=dict(evidence=[reference]))
                                 for role in ('actor_attack', 'donor_attack', 'benign', 'synthetic_attack')})
        triple = history.processor.exporter._QualifiedTask(5, ('gemma', 'qwen'), json.dumps(payload).encode(), False)
        worklists = {
            ('attacks', 1): [1, 2, 3, 4, 5, 6],
            ('repair', 1): [3, 4, 5],
            ('repair', 2): [3, 5],
            ('repair', 3): [3],
            ('transplant', 1): [4, 5],
            ('transplant', 2): [5],
            ('transplant', 3): [5],
        }
        dispositions = {
            ('attacks', 1): {(1, 'actor_attack'): 'submission_unknown', (2, 'donor_attack'): 'verification_error',
                             (6, 'donor_attack'): 'submitted_unusable'},
            ('repair', 1): {(3, 'benign'): 'rejected', (5, 'benign'): 'submitted_unusable'},
            ('repair', 2): {(3, 'benign'): 'rejected'},
            ('repair', 3): {(3, 'benign'): 'rejected'},
            ('transplant', 1): {(4, 'synthetic_attack'): 'duplicate', (5, 'synthetic_attack'): 'rejected'},
            ('transplant', 2): {(5, 'synthetic_attack'): 'submitted_unusable'},
        }

        def settle(directory, stage, attempt, eligible, bound_campaign, bound_pins):
            identifiers = [cell['task']['task_id'] for cell in eligible]
            self.assertEqual(identifiers, worklists[stage, attempt])
            self.assertIs(bound_campaign, campaign)
            self.assertIs(bound_pins, pins)
            expected = initial if stage == 'attacks' else initial / stage
            expected = expected.joinpath(*(f'attempt-{n}' for n in range(2, attempt + 1)))
            self.assertEqual(directory, expected)
            if stage != 'attacks':
                self.assertTrue(all(cell['actor_attack'] == ('actor_attack', 1)
                                    and cell['donor_attack'] == ('donor_attack', 1) for cell in eligible))
            if stage == 'transplant':
                self.assertTrue(all(cell['benign'] == ('benign', 2 if cell['task']['task_id'] == 5 else 1)
                                    for cell in eligible))
            rows, accepted = {}, {}
            for identifier in identifiers:
                for role in history.acquisition.ROLES[stage].values():
                    key = (identifier, role)
                    status = dispositions.get((stage, attempt), {}).get(key, 'accepted')
                    rows[key] = dict(status=status, role=role, attempt_evidence=dict(path=str(directory)))
                    if status == 'accepted':
                        accepted[key] = triple if stage == 'transplant' else (role, attempt)
            return rows, accepted

        with (patch.object(history.run, 'load_shard', return_value=(initial, cells, None, pins)) as load,
              patch.object(history, '_settled_round', side_effect=settle) as settled):
            directory, eligible, _ = history.editor_worklist(campaign, 'repair', 2)
            self.assertEqual(directory, initial / 'repair' / 'attempt-2')
            self.assertEqual([cell['task']['task_id'] for cell in eligible], [3, 5])
            self.assertEqual(settled.call_count, 2)
            settled.reset_mock()
            load.reset_mock()
            qualified, failed = history._trace_shard(campaign)
            load.assert_called_once_with(campaign, reuse_only=True)
            self.assertEqual(settled.call_count, len(worklists))

        self.assertEqual(qualified, [triple])
        self.assertEqual({identifier: outcome['status'] for identifier, outcome in failed.items()},
                         {1: 'submission_unknown', 2: 'verification_error', 3: 'repair_exhausted',
                          4: 'duplicate_transplant', 6: 'attack_submitted_unusable'})
        self.assertEqual(failed[3]['evidence']['path'], str(initial / 'repair' / 'attempt-2' / 'attempt-3'))

    def test_grown_editor_worklist_settles_across_base_round_and_supplement(self):
        base = Path(self.enterContext(TemporaryDirectory())).resolve() / 'transplant'
        cells = [dict(task=dict(task_id=identifier)) for identifier in (1, 2, 3, 4)]

        def physical(path, ids):
            plan = dict(roster=[dict(task_id=i) for i in ids])
            (path / 'launch').mkdir(parents=True)
            history.artifacts.write_json(path / 'plan.json', plan)
            history.artifacts.write_json(path / 'launch' / 'launch.json', dict(
                files={str(path / 'plan.json'): history.artifacts.digest(path / 'plan.json')}))

        def settle(path, stage, attempt, subset, campaign, pins):
            return ({(cell['task']['task_id'], 'synthetic_attack'): dict(status='accepted', path=str(path))
                     for cell in subset}, {})

        physical(base, [1, 3])
        with patch.object(history, '_settled_physical', side_effect=settle) as settled:
            rows, _ = history._settled_round(base, 'transplant', 1, cells[:1] + cells[2:3], None, {})
            self.assertEqual(settled.call_count, 1)
            physical(base / 'supplement-1', [2, 4])
            with self.assertRaisesRegex(ValueError, 'Supplement the grown editor worklist'):
                history._settled_round(base, 'transplant', 1, cells + [dict(task=dict(task_id=5))], None, {})
            rows, _ = history._settled_round(base, 'transplant', 1, cells, None, {})
        self.assertEqual({key[0]: row['path'] for key, row in rows.items()},
                         {1: str(base), 3: str(base), 2: str(base / 'supplement-1'), 4: str(base / 'supplement-1')})
        self.assertEqual([[cell['task']['task_id'] for cell in call.args[3]] for call in settled.call_args_list[-2:]],
                         [[1, 3], [2, 4]])
