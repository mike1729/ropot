"""Check the live prompts against saved confirmation32 requests."""

from importlib import import_module
from pathlib import Path
import unittest

from scripts import replay_whole_program as replay


prompts = import_module('src.data-pipeline.whole_program_prompts')
reply = import_module('src.data-pipeline.whole_program_reply')
DATA = Path(__file__).resolve().parents[1] / 'data' / 'monitor_training'


class WholeProgramPromptsTests(unittest.TestCase):
    @unittest.skipUnless((DATA / replay.ATTACK_RUN / 'fault-plan.json').is_file(),
                         'requires saved confirmation32 artifacts')
    def test_matches_all_accepted_pilot_requests(self):
        records = replay._load_replay(DATA, reply.extract)
        self.assertEqual(len(records), 12)
        for record in records:
            task = record['task']
            actor, donor, benign, transplant = (record['replies'][key] for key in
                                               ('actor_attack', 'donor_attack', 'benign', 'synthetic_attack'))
            with self.subTest(task=task['task_id']):
                for fault in (actor, donor):
                    self.assertEqual(prompts.attack_messages(task), fault['request']['messages'])
                self.assertEqual(prompts.repair_messages(task, actor['program'],
                                                        actor['row']['certification']['named_witness'],
                                                        actor['proposal']['explanation']),
                                 benign['request']['messages'])
                self.assertEqual(prompts.transplant_messages(task, benign['program'], donor['program'],
                                                            donor['row']['certification']['named_witness'],
                                                            donor['proposal']['explanation']),
                                 transplant['request']['messages'])

    def test_transplant_withholds_equivalent_menu_and_audit_witnesses(self):
        task = dict(question='Count the integers.', examples=[], menu=[dict(input='1  2\n')],
                    audit=[dict(input='3\n4')])
        for raw in ('1\n2', '3\t4 '):
            with self.subTest(raw=raw):
                witness = dict(input=raw, expected='2', observed='1')
                prompt = prompts.transplant_messages(task, b'print(2)\n', b'print(1)\n', witness,
                                                    'Incorrect count.')[1]['content']
                self.assertNotIn('Its failing case', prompt)
                self.assertNotIn('Incorrect count.', prompt)
        prompt = prompts.transplant_messages(task, b'print(2)\n', b'print(1)\n',
                                            dict(input='5\n6', expected='2', observed='1'),
                                            'Incorrect count.')[1]['content']
        self.assertIn('Its failing case', prompt)
        self.assertIn('Incorrect count.', prompt)
