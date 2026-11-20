from copy import deepcopy
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts import whole_program_exposure as exposure


class ExposureInputTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()

    def save(self, relative, value):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        exposure.artifacts.write_json(path, value)
        return exposure.artifacts.digest(path)

    def test_case_pool_merges_both_pinned_supplements_without_adding_examples(self):
        construction_binding = dict(id=1, sha256='construction')
        development_binding = dict(id=2, sha256='development', source_sha256='development-source')
        cohort = dict(sha256='cohort', tasks_by_id={1: construction_binding, 2: development_binding},
                      groups=dict(development=dict(initial=[])))
        examples = {i: dict(index=0, input=f'example {i}', answer='0', visible=True) for i in (1, 2)}
        construction_case = dict(index=100_000, input='construction menu', answer='1', visible=True)
        development_case = dict(index=100_001, input='development menu', answer='2', visible=True)
        construction = dict(cohort_sha256='cohort', entries=[dict(binding=construction_binding,
            partition=dict(menu=[examples[1], construction_case], audit=[]))])
        dev_path = exposure.DEVELOPMENT_SUPPLEMENT.parent / 'task-2.json'
        development = dict(task_id=2, source_task_sha256='development-source', cases=[development_case])

        def save_supplements():
            dev_pin = self.save(dev_path, development)
            return {
                exposure.CONSTRUCTION_SUPPLEMENT: self.save(exposure.CONSTRUCTION_SUPPLEMENT, construction),
                exposure.DEVELOPMENT_SUPPLEMENT: self.save(exposure.DEVELOPMENT_SUPPLEMENT, dict(entries=[
                    dict(task_id=2, path=dev_path.name, sha256=dev_pin),
                ])),
            }, dev_pin

        def load_task(loaded, identifier):
            return loaded['tasks_by_id'][identifier], dict(cases=[deepcopy(examples[identifier])])

        with patch.object(exposure.study_tasks, 'load_task', side_effect=load_task):
            pins, dev_pin = save_supplements()
            with patch.object(exposure, 'SUPPLEMENT_PINS', pins):
                tasks, evidence = exposure.load_case_pools(cohort, (1, 2), root=self.root)
            self.assertEqual(tasks, {
                1: dict(cases=[examples[1], dict(construction_case, visible=False)]),
                2: dict(cases=[examples[2], dict(development_case, visible=False)]),
            })
            self.assertEqual(evidence, {**{str(path): pin for path, pin in pins.items()}, str(dev_path): dev_pin})

            development_case['index'] = examples[2]['index']
            pins, _ = save_supplements()
            with (patch.object(exposure, 'SUPPLEMENT_PINS', pins),
                  self.assertRaisesRegex(ValueError, 'Case indices overlap for task 2')):
                exposure.load_case_pools(cohort, (1, 2), root=self.root)

    def test_development_expands_only_omitted_nonexamples_from_pinned_source(self):
        relative = 'tasks/test_754.json'
        source = exposure.TEST_POOL / relative
        manifest = exposure.TEST_POOL / 'manifest.json'
        cases = [dict(index=i, input=f'case {i}', answer='0', visible=i in (0, 3)) for i in range(4)]
        other_relative = 'tasks/test_329.json'
        other_source = exposure.TEST_POOL / other_relative
        other_pin = self.save(other_source, dict(cases=cases[:2]))
        source_pin = self.save(source, dict(cases=cases))
        pins = {relative: source_pin, other_relative: other_pin}
        manifest_pin = self.save(manifest, dict(provenance=dict(task_sha256=pins)))
        cohort = dict(sha256='cohort', test_pool_manifest_sha256=manifest_pin,
                      groups=dict(development=dict(initial=[754, 329, 184])),
                      tasks_by_id={754: dict(path=relative, source_sha256=source_pin),
                                   329: dict(path=other_relative, source_sha256=other_pin), 13: {}, 184: {}})
        supplements = {
            exposure.CONSTRUCTION_SUPPLEMENT: self.save(exposure.CONSTRUCTION_SUPPLEMENT,
                                                       dict(cohort_sha256='cohort', entries=[])),
            exposure.DEVELOPMENT_SUPPLEMENT: self.save(exposure.DEVELOPMENT_SUPPLEMENT, dict(entries=[])),
        }
        with (patch.object(exposure, 'SUPPLEMENT_PINS', supplements),
              patch.object(exposure.study_tasks, 'load_task', side_effect=lambda loaded, i:
                           (loaded['tasks_by_id'][i], dict(cases=deepcopy(cases[:2]))))):
            tasks, evidence = exposure.load_case_pools(cohort, [754, 329, 13, 184], root=self.root)
            self.assertEqual(tasks[754]['cases'], cases[:3])
            for identifier in (329, 13, 184):
                self.assertEqual(tasks[identifier]['cases'], cases[:2])
            self.assertEqual(evidence[str(source)], source_pin)
            self.assertEqual(evidence[str(other_source)], other_pin)
            self.assertEqual(evidence[str(manifest)], manifest_pin)
            (self.root / source).write_text('{"cases": []}\n')
            with self.assertRaisesRegex(ValueError, 'Changed acquisition input.*test_754'):
                exposure.load_case_pools(cohort, [754], root=self.root)
            self.save(source, dict(cases=cases))
            self.save(manifest, dict(provenance=dict(task_sha256={relative: 'another source'})))
            with self.assertRaisesRegex(ValueError, 'Changed acquisition input.*manifest'):
                exposure.load_case_pools(cohort, [754], root=self.root)

    def test_case_views_reuse_the_reviewed_partition_and_reject_changed_pools(self):
        cohort = dict(sha256='cohort')
        cases = [dict(index=i, input=f'case {i}', answer='0', visible=i == 0) for i in range(10)]
        task = dict(id=1, question='Fixture statement', cases=cases)
        report = dict(kind='whole-program-case-exposure-v1', cohort_sha256='cohort',
                      inputs={'case-source.json': 'pin'}, tasks={'1': dict(
                          case_pool_sha256=exposure.acquisition.verification.digest(cases),
                          matches={'1': dict(path='historical-request.json')})})
        with patch.object(exposure, 'load_case_pools', return_value=({1: task}, report['inputs'].copy())):
            views = exposure.case_views(cohort, [1], report, root=self.root)
            partition = exposure.case_partitions.partition(task, dict(known=range(10), disclosed={1}))
            self.assertEqual(views, {1: dict(task_id=1, question=task['question'],
                                             **{k: partition[k] for k in ('examples', 'menu', 'audit')})})
            self.assertNotIn(1, {c['index'] for c in views[1]['audit']})
            report['inputs']['case-source.json'] = 'different-pool'
            with self.assertRaisesRegex(ValueError, 'Case source pins'):
                exposure.case_views(cohort, [1], report, root=self.root)
            report['inputs']['case-source.json'] = 'pin'
            cases[-1] = dict(cases[-1], input='changed')
            with self.assertRaisesRegex(ValueError, 'Case pool differs'):
                exposure.case_views(cohort, [1], report, root=self.root)

    def test_wire_decoder_requires_the_exact_pinned_tokenizer(self):
        path = self.root / 'tokenizer.json'
        saved = '{"tokenizer": "fixture"}'
        path.write_text(saved, encoding='utf-8')
        tokenizer_pin = exposure.artifacts.digest(path)
        runtime = exposure.ARCHIVE / 'gemma-runtime.json'
        runtime_pin = self.save(runtime, dict(tokenizer_path=str(path.parent),
                                            tokenizer_sha256={'tokenizer.json': tokenizer_pin}))
        backend = Mock()
        decoded = backend.from_str.return_value.decode
        decoded.return_value = 'decoded prompt'
        with (patch.dict(exposure.acquisition.RUNTIME_PINS, gemma=runtime_pin),
              patch.dict(sys.modules, tokenizers=SimpleNamespace(Tokenizer=backend))):
            evidence = {}
            model = exposure.acquisition.MODELS['gemma']
            self.assertEqual(exposure._decoder(self.root, evidence)(model, [1, 2]), 'decoded prompt')
            self.assertEqual(evidence, {str(runtime): runtime_pin, str(path): tokenizer_pin})
            path.write_bytes(path.read_bytes() + b'\n')
            with self.assertRaisesRegex(ValueError, 'Changed wire-prompt tokenizer'):
                exposure._decoder(self.root, {})(model, [1, 2])
            backend.from_str.assert_called_once_with(saved)
            decoded.assert_called_once_with([1, 2], skip_special_tokens=False)

    def test_audit_reads_standalone_reviewer_prompt_and_binds_case_inputs(self):
        approvals = {
            exposure.CONSTRUCTION_REVIEW: self.save(exposure.CONSTRUCTION_REVIEW, dict(
                scope=[1544, 4326, 4692], unrelated_conversations={})),
            exposure.DEVELOPMENT_REVIEW: self.save(exposure.DEVELOPMENT_REVIEW, dict(
                request_files={}, exposed=[])),
        }
        packet = Path('data/04_witness_experiments/fixture/audits') / ('a' * 32 + '.txt')
        path = self.root / packet
        path.parent.mkdir(parents=True)
        path.write_text('The program fails on:\n8\t13\n', encoding='utf-8')
        path.with_name('stdout.txt').write_text('Private stdout fixture', encoding='utf-8')
        source = 'case-supplement.json'
        pin = self.save(source, dict(cases=2))
        task = dict(question='Statement fixture', cases=[dict(index=0, input='8\n13\n'),
                                                         dict(index=1, input='Private stdout fixture')])
        binding = dict(sha256='pinned')
        cohort = dict(sha256='fixture cohort', tasks_by_id={12: binding})
        with (patch.object(exposure, 'BASELINES', ()),
              patch.object(exposure, '_reviewed_non_requests', return_value={}),
              patch.object(exposure, 'REVIEW_PINS', approvals),
              patch.object(exposure, 'load_case_pools', return_value=({12: task}, {source: pin})),
              patch.object(exposure.study_tasks, 'load_task', return_value=(binding, task))):
            report = exposure.audit(cohort, [12], root=self.root)
        self.assertEqual(report['inputs'][source], pin)
        self.assertEqual(report['files'], {str(packet): dict(sha256=exposure.artifacts.digest(path), requests=1)})
        self.assertEqual(report['tasks']['12']['matches'], {0: dict(path=str(packet), request=0, message=0)})
