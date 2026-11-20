from base64 import b64encode
import json
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from scripts import process_whole_program_round as process
from tests import test_whole_program_acquisition as fixtures
from tests.test_whole_program_qualification import proposal, reply


artifacts = process.artifacts
read = fixtures.read


class ProcessRoundTests(unittest.TestCase):
    def setUp(self):
        self.acquisition = fixtures.AcquisitionRoundTests()
        self.acquisition.setUp()
        self.addCleanup(self.acquisition.doCleanups)
        self.directory = self.acquisition.root / 'round'
        self.outcome = self.directory / 'launch' / 'outcome.json'
        self.logs = {}
        self.failed_checks = set()
        self.runner = self.enterContext(patch.object(process.verification.runner, 'run', side_effect=self.native_run))
        self.enterContext(patch.object(process.journal, 'read_eval_log', side_effect=self.logs.__getitem__))
        self.launch = self.enterContext(patch.object(process.acquisition.launcher, 'launch'))
        self.receive = self.enterContext(patch.object(process.acquisition, 'receive_round'))

    def native_run(self, items, directory, **options):
        path = directory / 'fixture.eval'
        check = directory.parent
        if check.name.startswith('recovery-'):
            check = check.parent
        self.assertNotIn(str(path), self.logs, 'A resumed check must never run a second sandbox')
        path.write_bytes(str(path).encode())
        samples = []
        for index, item in enumerate(items):
            metadata = dict(program_base64=b64encode(item['program']).decode(), cases=item['cases'],
                            verification=item['verification'])
            outputs = []
            for case in item['cases']:
                value = case['answer']
                if check.name == 'named':
                    value = '3' if item['program'] == b'print(3)\n' else '2'
                elif check.parts[-3:] == ('91', 'benign', 'menu'):
                    value = '0'
                outputs.append(dict(index=case['index'], status='completed', stdout=value + '\n', stderr='',
                                    returncode=0))
                if value != case['answer']:
                    break
            samples.append(NS(id=index, error=None, metadata=metadata, store=dict(cases=outputs)))
        status = 'error' if check.parts[-3:] in self.failed_checks else 'success'
        log = NS(status=status, error=None, eval=NS(metadata=dict(offline_fixture=True, **options)),
                 location=str(path), samples=samples)
        self.logs[str(path)] = log
        return [log]

    def prepare(self, stage, cells, *, attempt=1):
        pin = self.acquisition.prepare(self.directory, stage, cells, attempt=attempt)
        artifacts.write_json(self.outcome, dict(status='offline_fixture'))
        evidence = dict(path=str(self.outcome), sha256=artifacts.digest(self.outcome))
        responses = {cell['task']['task_id']: {} for cell in cells}
        for family, role in process.acquisition.ROLES[stage].items():
            requests = read(self.directory / 'launch' / f'round-{family}.json')['requests']
            for cell, request in zip(cells, requests, strict=True):
                task = cell['task']
                witness = ('named fixture input' if stage == 'attacks'
                           else cell['actor_attack']['witnesses']['named']['input'])
                code = 'print(8)\n' if witness == '8\n' else 'print(3)\n'
                responses[task['task_id']][role] = dict(
                    status='completed', request=request, worker_reply=reply(json.dumps(proposal(code, witness))),
                    task_sha256=process.verification.digest(task), generator_sha256=self.acquisition.runtime_pins[family],
                    generation_evidence=evidence)
        self.receive.return_value = responses
        return pin

    def decisions(self, primary, directory=None):
        directory = (directory or self.directory) / 'review'
        packet_sha = artifacts.digest(directory / 'review-packet.json')
        sample = read(directory / 'private.json')['spot_check_ids']
        path = directory / 'decisions.json'
        artifacts.write_json(path, dict(packet_sha256=packet_sha, reviewer='primary', decisions=primary,
            spot_check=dict(packet_sha256=packet_sha, reviewer='second', decisions={key: primary[key] for key in sample}),
            adjudications={}))
        return path

    def test_attack_round_pauses_then_resumes_from_exact_review_and_journal(self):
        cells = [self.acquisition.cell(87)]
        pin = self.prepare('attacks', cells)
        report, accepted = process.process_round(self.directory, cells, expected_launch_sha256=pin)
        self.assertEqual((report['status'], accepted), ('pending_review', {}))
        self.assertEqual([row['status'] for row in report['rows']], ['pending_review'] * 2)
        self.assertFalse((self.directory / 'attempt.json').exists())
        self.assertEqual(self.runner.call_count, 4)
        review = self.directory / 'review'
        public = review / 'review-packet.json'
        decisions = {entry['id']: dict(passed=True, reason='Confirmed fixture', fault_family='boundary',
                                    witness_source='named') for entry in read(public)['items']}
        packet_sha = artifacts.digest(public)
        decisions_path = self.decisions(decisions)
        report, accepted = process.process_round(self.directory, cells, expected_launch_sha256=pin)

        self.assertEqual((report['status'], set(accepted)), ('complete', {(87, 'actor_attack'), (87, 'donor_attack')}))
        self.assertEqual(report, read(self.directory / 'attempt.json'))
        self.assertEqual(report['outcome_sha256'], artifacts.digest(self.outcome))
        evidence = dict(path=str(decisions_path), sha256=artifacts.digest(decisions_path), packet_sha256=packet_sha)
        self.assertTrue(all(result['review_evidence'] == evidence for result in accepted.values()))
        self.assertTrue(all(row['review'] == evidence for row in report['rows']))
        self.assertEqual(self.runner.call_count, 4)
        self.launch.assert_not_called()
        self.assertEqual(self.receive.call_count, 2)

        options = dict(expected_launch_sha256=pin, reuse_only=True)
        self.assertEqual(process.process_round(self.directory, cells, **options), (report, accepted))
        report_path = self.directory / 'attempt.json'
        original = report_path.read_bytes()
        changed = read(report_path)
        changed['rows'][0]['status'] = 'rejected'
        artifacts.write_json(report_path, changed)
        with self.assertRaisesRegex(ValueError, 'Completed acquisition attempt changed'):
            process.process_round(self.directory, cells, **options)
        report_path.write_bytes(original)
        next(iter(decisions.values()))['reason'] = 'Modified after completion'
        self.decisions(decisions)
        with self.assertRaisesRegex(ValueError, 'Completed acquisition attempt changed'):
            process.process_round(self.directory, cells, **options)
        self.assertEqual(self.runner.call_count, 4)

    def test_saved_only_requires_an_existing_finalized_report_before_processing(self):
        cells = [self.acquisition.cell(87)]
        pin = self.prepare('attacks', cells)
        with self.assertRaisesRegex(ValueError, 'requires a finalized attempt report'):
            process.process_round(self.directory, cells, expected_launch_sha256=pin, reuse_only=True)
        self.receive.assert_not_called()
        self.runner.assert_not_called()
        self.assertFalse((self.directory / 'qualification').exists())
        self.assertFalse((self.directory / 'review').exists())

    def test_saved_only_rejects_redirected_round_report_and_recovery(self):
        cells = [self.acquisition.cell(87)]
        pin = self.prepare('attacks', cells)
        for slot in self.receive.return_value[87].values():
            slot.update(status='submission_unknown', worker_reply=dict(error='Unresolved'))
        process.process_round(self.directory, cells, expected_launch_sha256=pin)
        self.receive.reset_mock()
        options = dict(expected_launch_sha256=pin, reuse_only=True)

        alias = self.directory.with_name('alias')
        alias.symlink_to(self.directory, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'round is outside its canonical path'):
            process.process_round(alias, cells, **options)
        report = self.directory / 'attempt.json'
        target = self.directory.with_name('report.json')
        report.rename(target)
        report.symlink_to(target)
        with self.assertRaisesRegex(ValueError, 'attempt evidence is outside its canonical path'):
            process.process_round(self.directory, cells, **options)
        report.unlink()
        target.rename(report)
        recovery = self.directory / 'verification-recovery-1'
        recovery.symlink_to(self.directory, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'Invalid verification recovery directory'):
            process.process_round(self.directory, cells, **options)
        self.receive.assert_not_called()

    def test_cached_sandbox_error_leaves_peers_reviewable_and_survives_resume(self):
        cells = [self.acquisition.cell(identifier) for identifier in (87, 12)]
        self.failed_checks.add(('87', 'actor_attack', 'named'))
        pin = self.prepare('attacks', cells)
        report, accepted = process.process_round(self.directory, cells, expected_launch_sha256=pin)
        self.assertEqual((report['status'], accepted), ('pending_review', {}))
        self.assertEqual([row['status'] for row in report['rows']], ['verification_error'] + ['pending_review'] * 3)
        public = read(self.directory / 'review' / 'review-packet.json')
        self.assertEqual(len(public['items']), 3)
        self.decisions({item['id']: dict(passed=True, reason='Confirmed', fault_family='boundary',
                                        witness_source='named') for item in public['items']})
        calls = self.runner.call_count
        report, accepted = process.process_round(self.directory, cells, expected_launch_sha256=pin)
        self.assertEqual(report, read(self.directory / 'attempt.json'))
        self.assertEqual([row['status'] for row in report['rows']], ['verification_error'] + ['accepted'] * 3)
        self.assertEqual(len(accepted), 3)
        self.assertEqual(self.runner.call_count, calls)

        original_report = (self.directory / 'attempt.json').read_bytes()
        old_reviews = {slot: result['review_evidence'] for slot, result in accepted.items()}
        named = self.directory / 'qualification' / '87' / 'actor_attack' / 'named'
        original_log = named / 'native' / 'fixture.eval'
        log_before = original_log.read_bytes()
        self.failed_checks.clear()
        options = dict(expected_launch_sha256=pin, recovery=1)
        pending, accepted = process.process_round(self.directory, cells, **options)
        self.assertEqual((pending['status'], accepted), ('pending_review', {}))
        with self.assertRaisesRegex(ValueError, 'requires a finalized attempt report'):
            process.process_round(self.directory, cells, expected_launch_sha256=pin, reuse_only=True)
        with self.assertRaisesRegex(ValueError, 'requires the latest verification recovery'):
            process.process_round(self.directory, cells, expected_launch_sha256=pin, recovery=0, reuse_only=True)
        recovery_dir = self.directory / 'verification-recovery-1'
        public = read(recovery_dir / 'review' / 'review-packet.json')
        slot, = public['items']
        self.assertEqual(self.runner.call_count, calls + 1)
        self.assertTrue((named / 'recovery-1' / 'native' / 'fixture.eval').is_file())
        self.decisions({slot['id']: dict(passed=True, reason='Confirmed after sandbox recovery',
                                        fault_family='boundary', witness_source='named')}, recovery_dir)
        recovered, accepted = process.process_round(self.directory, cells, **options)
        self.assertEqual(recovered, read(recovery_dir / 'attempt.json'))
        self.assertEqual(recovered['previous_attempt_sha256'], artifacts.sha256(original_report))
        self.assertEqual([row['status'] for row in recovered['rows']], ['accepted'] * 4)
        self.assertEqual(recovered['attempt'], report['attempt'])
        self.assertEqual(self.runner.call_count, calls + 1)
        self.assertEqual((self.directory / 'attempt.json').read_bytes(), original_report)
        self.assertEqual(original_log.read_bytes(), log_before)
        for key, evidence in old_reviews.items():
            self.assertEqual(accepted[key]['review_evidence'], evidence)
        self.assertEqual(process.process_round(self.directory, cells, expected_launch_sha256=pin, reuse_only=True),
                         (recovered, accepted))
        self.assertEqual(self.runner.call_count, calls + 1)
        self.launch.assert_not_called()

    def test_editor_report_distinguishes_rejected_unusable_and_unknown_replies(self):
        cells = [self.acquisition.cell(identifier) for identifier in (87, 12, 14, 91, 13)]
        cells[0]['actor_attack']['witnesses'] = dict(named=dict(input='8\n', expected='8', observed='7'))
        pin = self.prepare('repair', cells)
        self.receive.return_value[14]['benign'].update(status='submission_unknown',
                                                      worker_reply=dict(error='Unresolved'))
        self.receive.return_value[13]['benign'].update(status='submitted_unusable',
                                                      worker_reply=dict(submitted=True, error='Missing tokens'))
        options = dict(expected_launch_sha256=pin)
        pending, accepted = process.process_round(self.directory, cells, **options)
        self.assertEqual((pending['status'], accepted), ('pending_review', {}))
        self.assertEqual(self.runner.call_count, 10)
        review = self.directory / 'review'
        packet = review / 'review-packet.json'
        item, = read(packet)['items']
        decisions_path = self.decisions({item['id']: dict(passed=False, reason='Special-cased the fixture witness')})

        report, accepted = process.process_round(self.directory, cells, **options)
        self.assertEqual(report, read(self.directory / 'attempt.json'))
        self.assertEqual((report['status'], set(accepted)), ('complete', {(12, 'benign')}))
        self.assertEqual([row['status'] for row in report['rows']],
                         ['rejected', 'accepted', 'submission_unknown', 'rejected', 'submitted_unusable'])
        self.assertEqual(report['rows'][0]['review']['sha256'], artifacts.digest(decisions_path))
        self.assertEqual(self.runner.call_count, 10)
        self.launch.assert_not_called()


if __name__ == '__main__':
    unittest.main()
