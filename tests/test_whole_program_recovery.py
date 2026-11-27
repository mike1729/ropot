"""Offline checks of the post-acquisition attack recovery lane."""

from pathlib import Path
import unittest
from unittest.mock import patch

from scripts import whole_program_recovery as recovery
from scripts import whole_program_run as run


def row(status, reason=None):
    return dict(status=status, reason=reason)


def attacks(actor, donor):
    return 4, None, dict(actor_attack=actor, donor_attack=donor), {}


class RecoveryLaneTests(unittest.TestCase):
    def test_plan_keeps_accepted_sides_resends_provider_failures_and_retries_the_rest(self):
        accepted = row('accepted')
        state = {1: attacks(accepted, accepted),
                 2: attacks(row('rejected', 'Fault program fails a statement example'), accepted),
                 3: attacks(row('submitted_unusable', 'OpenRouter reported a streaming error'), accepted),
                 4: attacks(accepted, row('rejected', 'Cannot extract with thought status unclosed')),
                 5: attacks(row('submitted_unusable', 'Saved reply has no program'), row('rejected', 'Special case'))}
        self.assertEqual(recovery.derive_tasks(state), [
            dict(task_id=2, shard=4, actor_attack='retry', donor_attack='kept'),
            dict(task_id=3, shard=4, actor_attack='resend', donor_attack='kept'),
            dict(task_id=4, shard=4, actor_attack='kept', donor_attack='retry'),
            dict(task_id=5, shard=4, actor_attack='retry', donor_attack='retry')])
        for status in ('submission_unknown', 'verification_error', 'not_run'):
            with self.subTest(status=status), self.assertRaisesRegex(ValueError, 'unresolved'):
                recovery.derive_tasks({9: attacks(row(status), accepted)})

    def test_resendable_slots_were_never_sent_or_cut_off_by_the_provider(self):
        plan = dict(stage='attacks', roster=[dict(task_id=i) for i in (7, 3, 5, 9)])

        def slot(status, error=None):
            return dict(actor_attack=dict(status=status, worker_reply=dict(error=error)))

        replies = {7: slot('submitted_unusable', 'Unexpected OpenRouter finish reason'), 3: slot('completed'),
                   5: slot('not_run'), 9: slot('submitted_unusable', 'Saved reply has no program')}
        with patch.object(recovery.acquisition, 'receive_round', return_value=replies), \
                patch.object(recovery.acquisition, 'never_sent', return_value={5: replies[5]['actor_attack']}):
            slots = recovery._resendable(Path('round'), plan, 'a' * 64, 'gemma')
        self.assertEqual(list(slots), [7, 5])

    def test_round_paths_name_exactly_one_lane_target(self):
        root = Path('/runs/abc/recovery')
        for relative, target in (('attacks/gemma-retry', ('attacks', 'gemma', 'retry')),
                                 ('attacks/gemma-resend', ('attacks', 'gemma', 'resend')),
                                 ('attacks/qwen-retry', ('attacks', 'qwen', 'retry')),
                                 ('transplant', ('transplant', 1)), ('repair/attempt-2', ('repair', 2)),
                                 ('repair/attempt-2/attempt-3', ('repair', 3))):
            self.assertEqual(recovery._target_of(root, root / relative), target)
        for relative in ('attacks/qwen-resend', 'attacks/gemma-retry/extra', 'repair/attempt-3',
                         'repair/attempt-2/attempt-3/attempt-4', 'shard-04'):
            with self.subTest(relative=relative), self.assertRaisesRegex(ValueError, 'Not a recovery round'):
                recovery._target_of(root, root / relative)
        base = root / 'attacks' / 'gemma-retry'
        self.assertEqual(recovery._split_chain(base / 'continue-gemma-2'), (base, [base / 'continue-gemma-2']))
        nested = base / 'continue-gemma' / 'continue-gemma'
        self.assertEqual(recovery._split_chain(nested), (base, [base / 'continue-gemma', nested]))
        self.assertEqual(recovery._split_chain(base), (base, []))

    def test_launch_validation_sends_recovery_plans_to_the_lane(self):
        plan = dict(recovery=dict(plan_path='plan.json', plan_sha256='0' * 64), stage='attacks', attempt=2)
        with patch.object(recovery, 'validate_launch') as lane:
            run.validate_run_launch(Path('/lane/attacks/gemma-retry/launch'), dict(files={}), plan)
        lane.assert_called_once()
        with self.assertRaisesRegex(ValueError, 'Malformed recovery launch binding'):
            recovery.validate_launch(Path('/lane/launch'), dict(files={}), dict(plan, recovery=dict(plan_path='p')))


if __name__ == '__main__':
    unittest.main()
