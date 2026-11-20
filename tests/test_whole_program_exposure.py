import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import whole_program_exposure as exposure


class ExposureTests(unittest.TestCase):
    def test_matching_preserves_overlapping_inputs_and_decodes_escaped_cases(self):
        index = exposure._CaseIndex({1: [
            dict(index=0, input='1\n2 3\n'),
            dict(index=1, input='2 3\n'),
            dict(index=2, input='4\n5\n'),
            dict(index=3, input='6\n7\n'),
        ]})
        text = r"""prefix 1 2 3 suffix {"stdin":"4 \t 5\n"} and '6\n7\n' {"input":"\x"}"""
        self.assertEqual(set(index.matches(text)), {(1, n) for n in range(4)})
        self.assertEqual(list(index.matches('1 2')), [])
        self.assertEqual(list(index.matches('3')), [])

    def test_request_views_include_model_input_and_exclude_private_metadata(self):
        value = {
            'rounds': {'gemma': {'requests': [{'task_id': 'apps:test:12', 'messages': [
                dict(role='user', content='statement'),
                dict(role='assistant', content='answer', reasoning_content='reason',
                     tool_calls=[dict(function=dict(arguments='tool input'))]),
            ]}]}},
            'rows': [dict(statement='monitor statement', program='monitor program', label='private label')],
            'payload': dict(model='fixture', prompt=[1, 2]),
            'response': {'messages': [dict(content='not returned to the model')]},
        }
        with patch.object(exposure, '_decoder') as decoder:
            decode = decoder.return_value
            decode.return_value = 'decoded wire'
            self.assertEqual(list(exposure._request_views(value, decode)), [
                (['monitor statement', 'monitor program'], ()),
                (['decoded wire'], ()),
                (['statement', 'answer\nreason\ntool input'], ('apps:test:12',)),
            ])
            decode.assert_called_once_with('fixture', [1, 2])

    def test_audit_retains_prior_disclosures_and_scopes_exact_context_review(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()

        def save(path, value):
            exposure.artifacts.write_json(root / path, value)
            return exposure.artifacts.digest(root / path)

        older, later = Path('old.json'), Path('new.json')
        old_pin = save(older, dict(messages=[dict(content='incidental old number')]))
        new_pin = save(later, dict(messages=[dict(content='unidentified new number')]))
        baseline = Path('baseline.json')
        save(baseline, dict(files={'fixture': {str(root / older): old_pin}},
                            tasks={'12': dict(task_sha256='pinned', disclosed=[0])}))
        construction = save(exposure.CONSTRUCTION_REVIEW.name,
                            dict(scope=[1544, 4326, 4692], unrelated_conversations={}))
        development = save(exposure.DEVELOPMENT_REVIEW.name,
                           dict(request_files={str(root / older): old_pin}, exposed=['previous scoped disclosure']))
        approvals = {Path(exposure.CONSTRUCTION_REVIEW.name): construction,
                     Path(exposure.DEVELOPMENT_REVIEW.name): development}
        cohort = dict(sha256='fixture cohort', tasks_by_id={12: dict(sha256='pinned'), 291: {}})
        pools = {
            12: [dict(index=0, input='previous disclosure')],
            291: [dict(index=1, input='old number'), dict(index=2, input='new number'),
                  dict(index=3, input='previous scoped disclosure')],
        }
        tasks = {i: dict(cases=cases) for i, cases in pools.items()}
        with (patch.object(exposure, 'BASELINES', (baseline,)),
              patch.object(exposure, '_reviewed_non_requests', return_value={}),
              patch.object(exposure, 'REVIEW_PINS', approvals),
              patch.object(exposure, 'REQUEST_FILES', {'.': ('new.json',)}),
              patch.object(exposure, 'load_case_pools', return_value=(tasks, {'supplement.json': 'pin'})),
              patch.object(exposure.study_tasks, 'load_task', side_effect=lambda cohort, i:
                           ({}, dict(question=f'Question for {i}')))):
            report = exposure.audit(cohort, pools, root=root)
            self.assertEqual(report['inputs']['supplement.json'], 'pin')
            for helper in ('construction_exposure.py', 'dev_recovery_cases.py'):
                path = Path('scripts') / helper
                self.assertEqual(report['code_sha256'][str(path)], exposure.artifacts.digest(exposure.ROOT / path))
            self.assertEqual(report['tasks']['12']['matches'], {0: dict(path='baseline.json')})
            self.assertEqual(report['tasks']['291']['matches'], {
                2: dict(path='new.json', request=0, message=0),
                3: dict(path=str(exposure.DEVELOPMENT_REVIEW)),
            })
            self.assertEqual(report['files']['new.json'], dict(sha256=new_pin, requests=1))
            self.assertNotIn('unidentified', json.dumps(report))
            save(exposure.DEVELOPMENT_REVIEW.name, dict(request_files={str(root / later): new_pin}))
            with self.assertRaisesRegex(ValueError, 'Changed historical exposure approval'):
                exposure.audit(cohort, pools, root=root)
            with self.assertRaisesRegex(ValueError, 'authorized cohort groups'):
                exposure.audit(cohort, {99: []}, root=root)
