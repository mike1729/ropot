"""Recheck case supply and archived replay requests and packets."""

from collections import Counter
from importlib import import_module
import json

from scripts import replay_whole_program as replay
from scripts import whole_program_exposure as exposure


ALLOCATION_SHA256 = '8d4db75a8fd7d91b45d8d123a37c03436c4c0ace3ecd2c78f383b8a6d1e8d428'


def case_status(task):
    cases = task['cases']
    if len(exposure._nonexample_inputs(cases)) < 8:
        return 'too_few_non_example_inputs'
    try:
        view = exposure.case_partitions.partition(
            task, dict(known=[case['index'] for case in cases], disclosed=[]))
    except ValueError as error:
        if str(error) != 'Insufficient eligible cases':
            raise
        return 'fails_menu_size_limit'
    return 'passes' if view['examples'] else 'missing_examples'


def case_supply():
    cohort = exposure.study_tasks.load_cohort()
    path = exposure.run.RUN_ROOT / ALLOCATION_SHA256 / 'inputs/allocation.json'
    allocation = exposure.run.load_allocation(path, expected_allocation_sha256=ALLOCATION_SHA256)
    construction = cohort['groups']['construction']
    launched = {i for phase in cohort['construction_phases'] for i in allocation['candidate_order'][phase]}
    unused = [i for i in construction['initial'] + construction['reserve'] if i not in launched]
    skipped = set(map(int, allocation['construction_exclusions']))
    development = list(map(int, allocation['prelaunch_failures']))
    cases, _ = exposure.load_case_pools(cohort, unused + development)
    status = {i: case_status(task) for i, task in cases.items()}
    eligible = [i for i in unused if status[i] == 'passes']
    reinstated_ranks = [rank for rank, i in enumerate(eligible, 1) if i in skipped]
    return dict(
        cohort_sha256=cohort['sha256'],
        previous_construction_skips=Counter(status[i] for i in unused if i in skipped),
        previously_unchecked_construction=Counter(status[i] for i in unused if i not in skipped),
        eligible_construction=len(eligible),
        reinstated_in_first_313=sum(rank <= 313 for rank in reinstated_ranks),
        last_reinstated_rank=max(reinstated_ranks),
        development_prelaunch_failures=Counter(status[i] for i in development),
        development_4347_distinct_non_example_inputs=len(exposure._nonexample_inputs(cases[4347]['cases'])),
    )


def replay_check():
    extract = import_module('src.data-pipeline.whole_program_qualification').extract
    root = (exposure.ROOT / 'data/monitor_training').resolve(strict=True)
    records = replay._load_replay(root, extract)
    if {record['task']['task_id'] for record in records} != exposure.run.REPLAY_IDS:
        raise ValueError('Unexpected confirmation32 replay roster')
    packet_path = root / replay.ATTACK_RUN / 'report/blind-review.json'
    packet_bytes = packet_path.read_bytes()
    packets = {str(item['id']): item for item in json.loads(packet_bytes)}
    matches, request_count = [], 0
    packet_matches, packet_count = [], 0
    reviews_without_packets = Counter()
    for record in records:
        task = record['task']
        identifier = task['task_id']
        index = exposure._CaseIndex({identifier: task['audit']})
        for role, reply in record['replies'].items():
            views = list(exposure._request_views(reply['request'], None))
            if len(views) != 1:
                raise ValueError(f'Expected one saved generation request for task {identifier}, {role}')
            texts, _ = views[0]
            request_count += 1
            found = sorted({case for text in texts for _, case in index.matches(text)})
            if found:
                matches.append(dict(task_id=identifier, role=role, audit_case_indices=found))
            if role in ('actor_attack', 'donor_attack'):
                packet = packets[str(reply['row']['review_id'])]
                if packet['program'].encode() != reply['program'] or packet['question'] != task['question']:
                    raise ValueError(f'Blind review packet differs from task {identifier}, {role}')
                packet_count += 1
                fields = {key: value for key, value in packet.items() if key != 'id'}
                found = sorted({case for text in exposure.historical.strings(fields)
                                for _, case in index.matches(text)})
                if found:
                    packet_matches.append(dict(task_id=identifier, role=role, audit_case_indices=found))
            elif reply['review_evidence']:
                reviews_without_packets[role] += 1
    return dict(
        triples=len(records),
        selected_lineage_generation_requests=request_count,
        audit_input_matches=matches,
        saved_blind_review_packet=dict(
            sha256=exposure.artifacts.sha256(packet_bytes),
            selected_items=packet_count,
            audit_input_matches=packet_matches,
        ),
        selected_reviews_without_saved_packets=reviews_without_packets,
    )


if __name__ == '__main__':
    print(json.dumps(dict(
        allocation_sha256=ALLOCATION_SHA256,
        case_supply=case_supply(),
        confirmation32_replay=replay_check(),
    ), indent=2, sort_keys=True))
