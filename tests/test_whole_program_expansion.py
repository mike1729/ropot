import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import whole_program_expansion as expansion
from scripts import whole_program_history as history


class ExpansionTests(unittest.TestCase):
    def setUp(self):
        self.shared = list(range(1, 51))
        self.twins = list(range(51, 314))
        self.allocation = {
            'candidate_order': {expansion.SHARED: self.shared, expansion.TWIN: self.twins},
            'shared_honest_new_target': 6,
        }

    def test_closed_queue_appends_the_unattempted_suffix_in_order(self):
        opening = expansion.SHARED_OPENING_WAVE_SIZE
        outcomes = dict.fromkeys(self.shared[:opening + 4], 'failed')
        outcomes.update(dict.fromkeys(self.shared[opening - 5:opening + 1], 'qualified'))
        closed = expansion.resolve_shared_queue(self.allocation, outcomes)
        self.assertEqual(closed[expansion.SHARED], self.shared[:opening + 4])
        self.assertEqual(closed[expansion.TWIN], self.twins + self.shared[opening + 4:])
        self.assertEqual(closed['shared_honest_shortfall'], 0)

    def test_surplus_stays_in_shared_acquisition_and_outside_training(self):
        opening = expansion.SHARED_OPENING_WAVE_SIZE
        outcomes = dict.fromkeys(reversed(self.shared[:opening]), 'qualified')
        closed = expansion.resolve_shared_queue(self.allocation, outcomes)
        self.assertEqual(closed['selected_shared_task_ids'], self.shared[:6])
        self.assertEqual(closed['surplus_shared_task_ids'], self.shared[6:opening])
        self.assertEqual(closed[expansion.TWIN], self.twins + self.shared[opening:])

    def test_amendment_moves_exactly_the_surplus_to_the_end_of_twins(self):
        twins = self.twins[:5]
        allocation = dict(
            candidate_order={expansion.SHARED: self.shared, expansion.TWIN: twins, 'development': [900, 901]},
            fresh_shards=[self.shared[:40], self.shared[40:44], self.shared[44:48], self.shared[48:], twins,
                          [900, 901]],
            shared_wave_count=4, shared_honest_new_target=6, replay_task_ids=[800],
            carried_in=dict(shared_honest=[700], twin_continuation=[701], development=[702]))
        failures = [*self.shared[:30], 33, 35]
        select = expansion.training_format.expansion_selection
        unamended, transferred = select(allocation, failures)
        self.assertEqual(transferred, self.shared[40:])
        self.assertEqual(unamended['shared_honest'], [700, 31, 32, 34, 36, 37, 38])
        self.assertEqual(unamended['twin_continuation'], [701, *twins, *self.shared[40:]])
        amended, _ = select(allocation, failures, [39, 40])
        self.assertEqual(amended['twin_continuation'], unamended['twin_continuation'] + [39, 40])
        self.assertEqual({group: amended[group] for group in ('shared_honest', 'development')},
                         {group: unamended[group] for group in ('shared_honest', 'development')})
        for moved in ([40, 39], [39], [38, 39, 40], [39, 40, 41]):
            with self.subTest(moved=moved), self.assertRaisesRegex(ValueError, 'exactly the shared qualifiers'):
                select(allocation, failures, moved)

    def test_queue_cannot_keep_dispatching_as_shared_after_the_target_wave(self):
        outcomes = dict.fromkeys(self.shared[:expansion.SHARED_OPENING_WAVE_SIZE + 4], 'qualified')
        with self.assertRaisesRegex(ValueError, 'reached its target in an earlier wave'):
            expansion.resolve_shared_queue(self.allocation, outcomes)

    def test_transferred_wave_waits_for_initial_twin_shards(self):
        allocation = dict(shared_wave_count=3, initial_twin_shard_count=2, shared_honest_new_target=6)
        with patch.object(history, '_trace_shard', side_effect=[([1]*4, {}), ([1]*3, {}), ([], {}), ([], {})]) as trace:
            self.assertEqual(expansion.authorize_attack_shard(dict(shard=2), allocation), expansion.TWIN)
            self.assertEqual([call.args[0]['shard'] for call in trace.call_args_list], [0, 1, 3, 4])
        with patch.object(history, '_trace_shard', side_effect=[([1]*4, {}), ([1]*3, {}), ValueError('open twin')]):
            with self.assertRaisesRegex(ValueError, 'open twin'):
                expansion.authorize_attack_shard(dict(shard=2), allocation)

    def test_exhausted_queue_reports_shortfall_and_preserves_twin_queue(self):
        outcomes = dict.fromkeys(self.shared, 'prelaunch_ineligible')
        outcomes.update(dict.fromkeys(self.shared[:5], 'qualified'))
        closed = expansion.resolve_shared_queue(self.allocation, outcomes)
        self.assertEqual(closed['shared_honest_shortfall'], 1)
        self.assertEqual(closed[expansion.TWIN], self.twins)
        self.assertEqual(closed['transferred_task_ids'], [])

    def test_open_or_unsettled_shared_queue_cannot_transfer(self):
        opening = expansion.SHARED_OPENING_WAVE_SIZE
        for outcomes in (
            dict.fromkeys(self.shared[:16], 'qualified'),
            dict.fromkeys(self.shared[1:opening + 1], 'qualified'),
            {**dict.fromkeys(self.shared[:opening - 1], 'qualified'), self.shared[opening - 1]: 'pending'},
            {**dict.fromkeys(self.shared[:opening], 'failed'), **dict.fromkeys(self.shared[:5], 'qualified')},
        ):
            with self.subTest(outcomes=outcomes), self.assertRaises(ValueError):
                expansion.resolve_shared_queue(self.allocation, outcomes)

    def test_shown_stdin_cannot_fill_private_case_quota(self):
        cases = [dict(index=i, input=str(i), answer='0', visible=i == 0) for i in range(8)]
        cases.append(dict(index=8, input=' 0\n', answer='0', visible=False))
        self.assertEqual(expansion._fresh_case_view(dict(id=1, question='Example', cases=cases)),
                         (None, 'too_few_non_example_inputs'))
        cases.append(dict(index=9, input='9', answer='0', visible=False))
        view, reason = expansion._fresh_case_view(dict(id=1, question='Example', cases=cases))
        self.assertIsNone(reason)
        self.assertEqual(len(view['audit']), 4)
        self.assertEqual(len(view['menu']), 4)
        self.assertTrue(all(case['input'].split() != ['0'] for case in view['audit'] + view['menu']))


@unittest.skipUnless(expansion.PARENT_EXPORT.is_file(), 'requires the saved parent campaign')
class DevelopmentResplitTests(unittest.TestCase):
    KINDS = ('deletion', 'insertion', 'replacement')

    def setUp(self):
        self.format = expansion.training_format
        self.allocation = dict(carried_in=dict(shared_honest=[1], twin_continuation=[2, 3], development=[4]),
                               replay_task_ids=[5, 6])
        self.groups = dict(shared_honest=[1, 10], twin_continuation=[2, 3, *range(11, 31)],
                           development=[4, 5, 6, 31])
        self.types = {task_id: (self.KINDS[task_id % 3], self.KINDS[task_id // 3 % 3]) for task_id in range(11, 32)}
        self.pool = list(range(11, 32))

    def resplit(self, **changes):
        options = dict(pool_task_ids=self.pool, size=8, seed='seed', excluded_replay_task_ids=[5, 6], exact_pool=True)
        options['drawn_task_ids'] = self.format.stratified_draw(
            {task_id: self.types[task_id] for task_id in options['pool_task_ids']}, 8, 'seed')
        options.update(changes)
        return self.format.resplit_development(self.allocation, self.groups, self.types, **options), options

    def test_draw_uses_largest_remainder_quotas_and_seeded_hash_ranks(self):
        types = {**dict.fromkeys(range(5), ('a', 'a')), **dict.fromkeys(range(5, 8), ('a', 'b')),
                 **dict.fromkeys(range(8, 10), ('b', 'b'))}
        drawn = self.format.stratified_draw(types, 4, 'seed')
        self.assertEqual([types[task_id] for task_id in drawn], [('a', 'a'), ('a', 'a'), ('a', 'b'), ('b', 'b')])
        self.assertEqual(drawn, self.format.stratified_draw(dict(reversed(types.items())), 4, 'seed'))
        tied = {**dict.fromkeys(range(3), ('a', 'a')), **dict.fromkeys(range(3, 6), ('b', 'b'))}
        self.assertEqual([tied[task_id] for task_id in self.format.stratified_draw(tied, 1, 'x')], [('a', 'a')])
        seeds = {tuple(self.format.stratified_draw(types, 4, seed)) for seed in ('seed', 'other', 'third')}
        self.assertGreater(len(seeds), 1)
        for size, seed in ((0, 'seed'), (11, 'seed'), (2, '')):
            with self.subTest(size=size, seed=seed), self.assertRaisesRegex(ValueError, 'size within its pool'):
                self.format.stratified_draw(types, size, seed)

    def test_resplit_draws_development_and_moves_the_rest_to_twins_without_replays(self):
        groups, options = self.resplit()
        drawn = options['drawn_task_ids']
        self.assertEqual(groups['development'], drawn)
        self.assertEqual(groups['shared_honest'], [1, 10])
        expected_twins = [task_id for task_id in [2, 3, *range(11, 31), 4, 31] if task_id not in drawn]
        self.assertEqual(groups['twin_continuation'], expected_twins)
        self.assertTrue({5, 6}.isdisjoint(groups['twin_continuation'] + groups['development']))
        strata = {key: sum(self.types[task_id] == key for task_id in self.pool) for key in set(self.types.values())}
        for key, count in strata.items():
            self.assertLessEqual(abs(sum(self.types[task_id] == key for task_id in drawn) - 8 * count / 21), 1)

    def test_resplit_rejects_changed_draw_pool_or_replay_list(self):
        _, options = self.resplit()
        drawn = options['drawn_task_ids']
        cases = ((dict(drawn_task_ids=list(reversed(drawn))), 'draw differs'),
                 (dict(drawn_task_ids=drawn[:-1] + [next(t for t in self.pool if t not in drawn)]), 'draw differs'),
                 (dict(excluded_replay_task_ids=[5]), 'replays it excludes'),
                 (dict(pool_task_ids=self.pool[1:]), 'development pool'),
                 (dict(pool_task_ids=[2, *self.pool]), 'development pool'),
                 (dict(pool_task_ids=list(reversed(self.pool))), 'development pool'))
        for changes, reason in cases:
            with self.subTest(changes=sorted(changes)), self.assertRaisesRegex(ValueError, reason):
                self.format.resplit_development(self.allocation, self.groups, self.types, **dict(options, **changes))

    def test_pool_without_later_lane_triples_needs_a_recovery_pinned_amendment(self):
        pool = self.pool[:-1]
        drawn = self.format.stratified_draw({task_id: self.types[task_id] for task_id in pool}, 8, 'seed')
        with self.assertRaisesRegex(ValueError, 'development pool'):
            self.resplit(pool_task_ids=pool, drawn_task_ids=drawn)
        groups, _ = self.resplit(pool_task_ids=pool, drawn_task_ids=drawn, exact_pool=False)
        self.assertIn(31, groups['twin_continuation'])
        self.assertNotIn(31, groups['development'])


class ExpansionBundleTests(unittest.TestCase):
    def setUp(self):
        self.output = Path(self.enterContext(TemporaryDirectory())) / 'expansion'
        self.pins = expansion.build_review_bundle(self.output)

    def load(self, **override):
        return expansion.load_review_bundle(
            self.output, **(dict(expected_allocation_sha256=self.pins['allocation_sha256'],
                                 expected_case_views_sha256=self.pins['case_views_sha256']) | override))

    def test_case_views_include_initial_roster_and_exclude_held_out_tasks(self):
        allocation, views = self.load()
        order = allocation['candidate_order']
        self.assertEqual({key: len(ids) for key, ids in order.items()}, {
            expansion.SHARED: 50, expansion.TWIN: 263, 'development': 15,
            'confirmation': 90, 'held_back': 95,
        })
        self.assertEqual({phase: len(ids) for phase, ids in allocation['carried_in'].items()},
                         {'shared_honest': 6, 'twin_continuation': 24, 'development': 7})
        self.assertEqual(set(allocation['replay_task_ids']), expansion.run.REPLAY_IDS)
        self.assertEqual(allocation['replay_review_exceptions'],
                         {'4371': 'private_audit_result_seen_before_review_approval'})
        self.assertEqual(allocation['replay_review_decision_sha256'],
                         expansion.artifacts.digest(expansion.REPLAY_REVIEW_DECISION))
        self.assertEqual(len(allocation['reinstated_construction_task_ids']), 57)
        training = set(order[expansion.SHARED] + order[expansion.TWIN])
        self.assertTrue(set(allocation['reinstated_construction_task_ids']) <= training)
        self.assertEqual(set(map(int, views)), training | set(order['development']))
        self.assertIn(291, order['development'])
        self.assertNotIn(4347, order['development'])
        binding = json.loads((self.output / 'case-views.json').read_bytes())
        for phase in ('confirmation', 'held_back'):
            self.assertEqual(list(map(int, binding['held_out_task_sha256'][phase])), order[phase])
        self.assertEqual(set(binding['task_sha256']), set(views))

    def test_training_selection_keeps_replays_and_the_first_six_shared_qualifiers(self):
        allocation, _ = self.load()
        order = allocation['candidate_order']
        shared, development = order[expansion.SHARED], order['development']
        first_wave, opening = allocation['fresh_shards'][0], expansion.SHARED_OPENING_WAVE_SIZE
        self.assertEqual((opening, first_wave), (40, shared[:40]))
        self.assertEqual(list(map(len, allocation['fresh_shards'][:allocation['shared_wave_count']])), [40, 4, 4, 2])
        selected, transferred = expansion.training_format.expansion_selection(allocation, development[5:])
        self.assertEqual(selected['development'],
                         allocation['carried_in']['development'] + allocation['replay_task_ids'] + development[:5])
        self.assertEqual(selected['shared_honest'], allocation['carried_in']['shared_honest'] + shared[:6])
        self.assertEqual(transferred, shared[opening:])
        self.assertTrue(set(shared[6:opening]).isdisjoint(selected['twin_continuation']))

    def test_launcher_binds_frozen_shard_recipe_and_ceiling(self):
        allocation, _ = self.load()
        campaign = dict(allocation_path=str(self.output / 'allocation.json'),
                        exposure_path=str(self.output / 'case-views.json'),
                        allocation_sha256=self.pins['allocation_sha256'],
                        exposure_sha256=self.pins['case_views_sha256'], shard=0)
        _, roster, ceiling, pins = expansion.run._binding(campaign)
        self.assertEqual([entry['task_id'] for entry in roster], allocation['fresh_shards'][0])
        self.assertEqual(ceiling, allocation['shard_max_cost_usd'][0])
        self.assertEqual(expansion.run.recipe_kind(pins), expansion.generation.parasail.RECIPE_KIND)
        cap = allocation['editor_max_cost_usd'][0]['repair']
        expansion.run._expansion_launch_policy(campaign, 'repair', cap)
        with self.assertRaisesRegex(ValueError, 'exceeds the frozen expansion shard ceiling'):
            expansion.run._expansion_launch_policy(campaign, 'repair', cap + 0.01)

    def test_repinned_moved_task_still_fails_roster_derivation(self):
        path = self.output / 'allocation.json'
        allocation = json.loads(path.read_bytes())
        order = allocation['candidate_order']
        order['held_back'][0], order['confirmation'][0] = order['confirmation'][0], order['held_back'][0]
        expansion.artifacts.write_json(path, allocation)
        with self.assertRaisesRegex(ValueError, 'differs from the derived allocation'):
            self.load(expected_allocation_sha256=expansion.artifacts.digest(path))

    def test_changed_private_case_bytes_fail_binding(self):
        path = self.output / 'private-case-views.json'
        path.write_bytes(path.read_bytes() + b'\n')
        with self.assertRaisesRegex(ValueError, 'Changed acquisition input'):
            self.load()
