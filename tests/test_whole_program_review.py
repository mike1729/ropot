import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import whole_program_review as review


class ReviewTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name).resolve() / 'review'
        self.packet_path = self.directory / 'review-packet.json'
        self.decisions_path = self.directory / 'decisions.json'
        self.mapping_path = self.directory / 'private.json'
        self.attempt_sha = 'a' * 64
        self.entries = [(task_id, role, dict(task_id=task_id, statement=f'Task {task_id}',
                         program=f'print({task_id}) # {number}', explanation='A fault', examples=[],
                         witnesses={'named': {'input': '0\n'}},
                         generator_sha256='private-model-pin', provider='private-provider', role=role))
                        for task_id in (1, 2, 3) for number, role in enumerate(('actor_attack', 'donor_attack'))]

    def resolve(self, entries=None, *, attempt_sha256=None, reuse_only=False):
        return review.resolve(self.directory, 'attacks', self.entries if entries is None else entries,
                              attempt_sha256=attempt_sha256 or self.attempt_sha, reuse_only=reuse_only)

    def decisions(self):
        return {item['id']: dict(passed=True, reason='Verified', fault_family='boundary', witness_source='named')
                for item in json.loads(self.packet_path.read_bytes())['items']}

    def write_decisions(self, decisions, *, packet_sha=None, spot_check=None, adjudications=None):
        packet_sha = packet_sha or review.artifacts.digest(self.packet_path)
        sample = json.loads(self.mapping_path.read_bytes())['spot_check_ids']
        check = dict(packet_sha256=packet_sha, reviewer='second', decisions={key: decisions.get(key) for key in sample})
        review.artifacts.write_json(self.decisions_path, dict(decisions=decisions, reviewer='first',
            packet_sha256=packet_sha, spot_check=check if spot_check is None else spot_check,
            adjudications=adjudications or {}))

    def test_review_round_trip_keeps_labels_private_and_binds_exact_decision_bytes(self):
        self.assertIsNone(self.resolve())
        packet = self.packet_path.read_bytes()
        private = json.loads(self.mapping_path.read_bytes())
        self.assertEqual(private['packet_sha256'], review.artifacts.sha256(packet))
        self.assertEqual(private['attempt_sha256'], self.attempt_sha)
        self.assertEqual(len(private['spot_check_ids']), 1)
        expected = {'statement', 'program', 'explanation', 'examples', 'witnesses', 'id'}
        for item in json.loads(packet)['items']:
            self.assertEqual(set(item), expected)
            self.assertRegex(item['id'], r'^[0-9a-f]{16}$')
        self.assertIsNone(self.resolve(reversed(self.entries)))
        self.assertEqual(self.packet_path.read_bytes(), packet)

        decisions = self.decisions()
        decisions[next(iter(decisions))] = dict(passed=False, reason='Invalid witness')
        self.write_decisions(decisions)
        actual = self.resolve()
        self.assertEqual(set(actual), {(task, role) for task, role, _ in self.entries})
        for opaque, slot in private['slots'].items():
            decision, evidence = actual[tuple(slot)]
            self.assertEqual(decision, decisions[opaque])
            self.assertEqual(evidence, dict(path=str(self.decisions_path.resolve()),
                                            sha256=review.artifacts.digest(self.decisions_path),
                                            packet_sha256=private['packet_sha256']))

    def test_empty_review_does_not_create_a_packet(self):
        self.assertEqual(self.resolve([]), {})
        self.assertFalse(self.directory.exists())

    def test_saved_only_requires_packet_and_decisions_without_writing(self):
        self.assertEqual(self.resolve([], reuse_only=True), {})
        with self.assertRaisesRegex(ValueError, 'Missing saved review packet'):
            self.resolve(reuse_only=True)
        self.assertFalse(self.directory.exists())
        self.assertIsNone(self.resolve())
        with self.assertRaisesRegex(ValueError, 'Missing saved review decisions'):
            self.resolve(reuse_only=True)
        self.assertFalse(self.decisions_path.exists())
        self.write_decisions(self.decisions())
        self.assertEqual(self.resolve(reuse_only=True), self.resolve())

    def test_saved_only_rejects_redirected_review_and_decisions(self):
        self.resolve()
        self.write_decisions(self.decisions())
        for path in (self.directory, self.decisions_path):
            with self.subTest(path=path):
                target = self.directory.with_name('other-review')
                path.rename(target)
                path.symlink_to(target, target_is_directory=target.is_dir())
                with self.assertRaisesRegex(ValueError, 'Saved review evidence is outside its canonical path'):
                    self.resolve(reuse_only=True)
                path.unlink()
                target.rename(path)

    def test_review_rejects_missing_extra_or_malformed_decisions(self):
        self.assertIsNone(self.resolve())
        decisions = self.decisions()
        slot = next(iter(decisions))
        for bad, wrong_pin in (
            (decisions, 'f' * 64),
            ({key: value for key, value in decisions.items() if key != slot}, None),
            (dict(decisions, extra=dict(passed=False, reason='No')), None),
            (dict(decisions, **{slot: dict(passed=1, reason='No')}), None),
            (dict(decisions, **{slot: dict(passed=False, reason='  ')}), None),
        ):
            with self.subTest(bad=bad, wrong_pin=wrong_pin):
                self.write_decisions(bad, packet_sha=wrong_pin)
                with self.assertRaises(ValueError):
                    self.resolve()

    def test_transplant_review_requires_an_explicit_boolean_duplicate(self):
        packet = dict(task_id=1, statement='A task', program='print(0)', explanation='A fault',
                      witnesses={}, edit={}, benign='print(1)', actor_fault={}, donor_fault={})
        slot = (1, 'synthetic_attack')
        entries = [(*slot, packet)]
        self.assertIsNone(review.resolve(self.directory, 'transplant', entries, attempt_sha256=self.attempt_sha))
        opaque, = self.decisions()
        rejected = dict(passed=False, reason='Rejected')
        for malformed in (rejected, dict(rejected, duplicate='false'), dict(rejected, duplicate=0),
                          dict(rejected, passed=True, duplicate=True)):
            with self.subTest(malformed=malformed):
                self.write_decisions({opaque: malformed})
                with self.assertRaisesRegex(ValueError, 'explicit boolean duplicate'):
                    review.resolve(self.directory, 'transplant', entries, attempt_sha256=self.attempt_sha)
        decision = dict(rejected, duplicate=True)
        self.write_decisions({opaque: decision})
        reviews = review.resolve(self.directory, 'transplant', entries, attempt_sha256=self.attempt_sha)
        self.assertEqual(reviews[slot][0], decision)

        other = dict(rejected, duplicate=False)
        check = dict(packet_sha256=review.artifacts.digest(self.packet_path), reviewer='second',
                     decisions={opaque: other})
        self.write_decisions({opaque: decision}, spot_check=check)
        with self.assertRaisesRegex(ValueError, 'exactly the spot-check disagreements'):
            review.resolve(self.directory, 'transplant', entries, attempt_sha256=self.attempt_sha)
        self.write_decisions({opaque: decision}, spot_check=check, adjudications={opaque: other})
        reviews = review.resolve(self.directory, 'transplant', entries, attempt_sha256=self.attempt_sha)
        self.assertEqual(reviews[slot][0], other)

    def test_spot_check_requires_exact_rounded_sample_and_independent_identification(self):
        entries = self.entries + [(task, role, dict(packet, task_id=task))
            for (task, (original, role, packet)) in zip(range(4, 10), self.entries, strict=True)]
        self.assertIsNone(self.resolve(entries))
        private = json.loads(self.mapping_path.read_bytes())
        packet_order = [item['id'] for item in json.loads(self.packet_path.read_bytes())['items']]

        def spot_check_rank(opaque):
            rank_input = json.dumps(['spot-check', self.attempt_sha, opaque], indent=2) + '\n'
            return review.artifacts.sha256(rank_input.encode())

        sample = private['spot_check_ids']
        self.assertEqual(sample, sorted(packet_order, key=spot_check_rank)[:2])
        self.assertNotEqual(set(sample), set(packet_order[:2]))
        first = self.decisions()
        second = {key: first[key] for key in private['spot_check_ids']}
        check = dict(packet_sha256=private['packet_sha256'], reviewer='second', decisions=second)
        for invalid in (dict(check, packet_sha256='f' * 64), dict(check, reviewer=' FIRST '),
                        dict(check, decisions={}), dict(check, decisions=first)):
            with self.subTest(invalid=invalid):
                self.write_decisions(first, spot_check=invalid)
                with self.assertRaisesRegex(ValueError, 'distinct second reviewer'):
                    self.resolve(entries)
        self.write_decisions(first, spot_check=check)
        self.assertEqual(len(self.resolve(entries)), 12)

    def test_overlapping_decisions_need_adjudication_only_for_label_disagreement(self):
        self.assertIsNone(self.resolve())
        first = self.decisions()
        private = json.loads(self.mapping_path.read_bytes())
        opaque, = private['spot_check_ids']
        second = dict(packet_sha256=private['packet_sha256'], reviewer='second',
                      decisions={opaque: dict(first[opaque], reason='Different wording')})
        self.write_decisions(first, spot_check=second)
        self.assertEqual(self.resolve()[tuple(private['slots'][opaque])][0], first[opaque])
        second['decisions'][opaque]['fault_family'] = 'other'
        self.write_decisions(first, spot_check=second)
        with self.assertRaisesRegex(ValueError, 'exactly the spot-check disagreements'):
            self.resolve()
        second['decisions'][opaque]['passed'] = False
        self.write_decisions(first, spot_check=second)
        with self.assertRaisesRegex(ValueError, 'exactly the spot-check disagreements'):
            self.resolve()
        for reason in ('', 'The second reviewer reproduced a valid counterexample.'):
            final = dict(passed=False, reason=reason)
            self.write_decisions(first, spot_check=second, adjudications={opaque: final})
            if reason:
                self.assertEqual(self.resolve()[tuple(private['slots'][opaque])][0], final)
            else:
                with self.assertRaisesRegex(ValueError, 'decision and a reason'):
                    self.resolve()

    def test_two_rejections_ignore_extra_approval_labels(self):
        self.assertIsNone(self.resolve())
        first = self.decisions()
        private = json.loads(self.mapping_path.read_bytes())
        opaque, = private['spot_check_ids']
        first[opaque] = dict(passed=False, reason='Invalid witness', fault_family='boundary')
        check = dict(packet_sha256=private['packet_sha256'], reviewer='second',
                     decisions={opaque: dict(passed=False, reason='Fault did not reproduce', fault_family='other')})
        self.write_decisions(first, spot_check=check)
        self.assertEqual(self.resolve()[tuple(private['slots'][opaque])][0], first[opaque])

    def test_review_rejects_changed_inputs_or_published_packet(self):
        self.assertIsNone(self.resolve())
        self.write_decisions(self.decisions())
        task, role, packet = self.entries[0]
        for entries, pin in (([(task, role, dict(packet, program='print(0)')), *self.entries[1:]], self.attempt_sha),
                             (self.entries, 'f' * 64)):
            with self.subTest(entries=entries, pin=pin):
                with self.assertRaisesRegex(ValueError, 'differs from the current acquisition attempt'):
                    self.resolve(entries, attempt_sha256=pin)
        self.packet_path.write_bytes(self.packet_path.read_bytes() + b' ')
        with self.assertRaisesRegex(ValueError, 'differs from the current acquisition attempt'):
            self.resolve()
