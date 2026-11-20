from copy import deepcopy
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from scripts import whole_program_verifier as journal
from tests.test_verification import native, task, v


qualification = import_module('src.data-pipeline.whole_program_qualification')


class VerificationJournalTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name).resolve() / 'check'
        self.candidates = [(task(), 'a' * 64, program) for program in (b'print(input())', b'print(99)')]
        self.log = native(self.candidates[0][0], self.candidates[0][2])
        failed = native(self.candidates[1][0], self.candidates[1][2]).samples[0]
        failed.id = 1
        failed.store['cases'] = [dict(failed.store['cases'][0], stdout='99')]
        self.log.samples.append(failed)
        self.native_path = self.directory / 'native' / 'fixture.eval'
        self.runner = self.enterContext(mock.patch.object(v.runner, 'run', side_effect=self._run))
        self.reader = self.enterContext(mock.patch.object(journal, 'read_eval_log', return_value=self.log))

    def _run(self, items, directory, **_):
        self.assertEqual(directory, self.native_path.parent)
        self.native_path.write_bytes(b'fixture native capture')
        self.log.location = str(self.native_path)
        return [self.log]

    def test_resume_rederives_ordered_verdicts_and_evidence_with_no_execution(self):
        initial = journal.verify(self.candidates, self.directory)
        self.assertEqual([row['status'] for row in initial], ['passed', 'failed'])
        self.reader.assert_not_called()
        self.log.samples.reverse()
        self.assertEqual(journal.verify(self.candidates, self.directory, reuse_only=True), initial)
        self.reader.assert_called_once_with(str(self.native_path))
        refs = journal.evidence_references(initial)
        self.assertEqual([ref['sample_id'] for ref in refs], [0, 1])
        self.assertEqual({ref['sha256'] for ref in refs}, {journal.artifacts.digest(self.native_path)})
        self.runner.assert_called_once()

    def test_saved_only_rejects_redirected_check_journal_and_native_log(self):
        journal.verify(self.candidates, self.directory)
        paths = [self.directory, self.directory / 'verification.json', self.native_path.parent, self.native_path]
        for path in paths:
            with self.subTest(path=path):
                target = self.directory.with_name('other-check')
                path.rename(target)
                path.symlink_to(target, target_is_directory=target.is_dir())
                with self.assertRaisesRegex(ValueError, 'Saved verification .* is outside its canonical path'):
                    journal.verify(self.candidates, self.directory, reuse_only=True)
                path.unlink()
                target.rename(path)
        self.reader.assert_not_called()
        self.runner.assert_called_once()

    def test_changed_worklists_or_native_bytes_cannot_reuse_saved_checks(self):
        journal.verify(self.candidates, self.directory)
        changed = deepcopy(self.candidates)
        changed[0][0]['cases'][0]['answer'] = '100'
        for candidates in (changed, list(reversed(self.candidates))):
            with self.assertRaisesRegex(ValueError, 'Changed verification worklist'):
                journal.verify(candidates, self.directory)
        self.native_path.write_bytes(b'tampered capture')
        with self.assertRaisesRegex(ValueError, 'Changed verification log'):
            journal.verify(self.candidates, self.directory)
        self.reader.assert_not_called()
        self.runner.assert_called_once()

    def test_resume_checks_native_samples_instead_of_trusting_journal(self):
        journal.verify(self.candidates, self.directory)
        changes = self.log.samples[0].store['cases']
        changes.pop()
        with self.assertRaisesRegex(ValueError, 'Incomplete passing coverage'):
            journal.verify(self.candidates, self.directory)
        self.runner.assert_called_once()

    def test_native_infrastructure_failure_stays_generic_across_resume(self):
        self.log.status = 'error'
        self.log.samples.clear()
        initial = journal.verify(self.candidates, self.directory)
        self.assertEqual([row['status'] for row in initial], ['error', 'error'])
        self.assertEqual(initial[0]['feedback'], {'status': 'verification_error'})
        self.assertEqual(journal.verify(self.candidates, self.directory), initial)
        self.runner.assert_called_once()

    def test_failed_native_log_raises_slot_verification_error_on_first_pass_and_resume(self):
        self.log.status = 'error'
        self.log.samples.clear()
        self.native_path = self.directory / 'shown' / 'native' / 'fixture.eval'
        view = dict(examples=[task()['cases'][0]], menu=[])
        for _ in range(2):
            with self.assertRaisesRegex(qualification.VerificationError, 'examples and menu'):
                qualification.certify_fault(view, b'print(input())', {}, (b'print(0)', b'print(1)'),
                                            journal.verify, self.directory)
        self.runner.assert_called_once()
        self.reader.assert_called_once_with(str(self.native_path))

    def test_interrupted_directory_with_no_journal_is_never_reexecuted(self):
        self.native_path.parent.mkdir(parents=True)
        self.native_path.write_bytes(b'interrupted capture')
        for recovery in (0, 1):
            with self.assertRaisesRegex(qualification.VerificationError, 'need reconciliation'):
                journal.verify(self.candidates, self.directory, recovery=recovery)
        with self.assertRaisesRegex(ValueError, 'Missing saved verification journal or worklist claim'):
            journal.verify(self.candidates, self.directory, reuse_only=True)
        self.assertEqual(self.native_path.read_bytes(), b'interrupted capture')
        self.runner.assert_not_called()

    def test_saved_only_without_evidence_fails_closed_before_creating_anything(self):
        for recovery in (0, 1):
            with self.assertRaisesRegex(ValueError, 'Missing saved verification journal or worklist claim'):
                journal.verify(self.candidates, self.directory, recovery=recovery, reuse_only=True)
        self.assertFalse(self.directory.exists())
        self.runner.assert_not_called()

    def test_sandbox_startup_failure_keeps_same_slot_error_on_resume(self):
        self.runner.side_effect = RuntimeError('Docker startup failed')
        reasons = []
        for reuse_only in (False, True):
            with self.assertRaises(qualification.VerificationError) as error:
                journal.verify(self.candidates, self.directory, reuse_only=reuse_only)
            reasons.append(str(error.exception))
        self.assertEqual(*reasons)
        self.runner.assert_called_once()

    def test_recovery_preserves_failed_journals_and_reuses_first_valid_verdicts(self):
        valid_log = self.log
        logs = {}
        self.reader.side_effect = logs.__getitem__
        for wave in (0, 1, 2):
            directory = self.directory / f'recovery-{wave}' if wave else self.directory
            self.native_path = directory / 'native' / 'fixture.eval'
            self.log = deepcopy(valid_log)
            if wave < 2:
                self.log.status = 'error'
                self.log.samples.clear()
            logs[str(self.native_path)] = self.log
            verdicts = journal.verify(self.candidates, self.directory, recovery=wave)
            self.assertEqual([row['status'] for row in verdicts],
                             ['error', 'error'] if wave < 2 else ['passed', 'failed'])
            self.assertTrue((directory / 'verification.json').exists())
            self.assertEqual([ref['path'] for ref in verdicts[0]['evidence_references']], list(logs))
        self.assertEqual(journal.verify(self.candidates, self.directory, recovery=3), verdicts)
        self.assertFalse((self.directory / 'recovery-3').exists())
        self.assertEqual(self.runner.call_count, 3)

    def test_new_check_first_reached_during_recovery_belongs_to_current_wave(self):
        self.native_path = self.directory / 'recovery-2' / 'native' / 'fixture.eval'
        initial = journal.verify(self.candidates, self.directory, recovery=2)
        self.assertEqual(journal.verify(self.candidates, self.directory, recovery=2), initial)
        self.assertFalse((self.directory / 'native').exists())
        self.assertFalse((self.directory / 'recovery-1').exists())
        self.runner.assert_called_once()

    def test_interrupted_check_can_recover_only_its_original_worklist(self):
        original = self.native_path

        def interrupted(*args, **kwargs):
            original.write_bytes(b'interrupted native capture')
            raise RuntimeError('Docker startup interrupted')

        self.runner.side_effect = interrupted
        with self.assertRaises(qualification.VerificationError):
            journal.verify(self.candidates, self.directory)
        with self.assertRaisesRegex(ValueError, 'Changed verification worklist'):
            journal.verify(list(reversed(self.candidates)), self.directory, recovery=1)
        self.assertFalse((self.directory / 'recovery-1').exists())
        self.native_path = self.directory / 'recovery-1' / 'native' / 'fixture.eval'
        self.runner.side_effect = self._run
        self.assertEqual([row['status'] for row in journal.verify(self.candidates, self.directory, recovery=1)],
                         ['passed', 'failed'])
        self.assertEqual(original.read_bytes(), b'interrupted native capture')
        self.assertEqual(self.runner.call_count, 2)


if __name__ == '__main__':
    unittest.main()
