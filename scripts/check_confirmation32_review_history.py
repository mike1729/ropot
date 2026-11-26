"""Check readable pilot review history without publishing transcript contents."""

import argparse
from collections import Counter
from importlib import import_module
import json
from pathlib import Path

from scripts import replay_whole_program as replay
from scripts import whole_program_exposure as exposure


PILOT_SESSION = '01a1f362-2277-7542-8e33-7f8549eb48cb'
INHERITED_SESSION = '01a1f049-1363-7351-9bb7-10e52c3170b2'
REVIEW_CUTOFFS = {
    'inherited': '2026-11-19T10:37:37.297Z',
    'pilot': '2026-11-19T13:40:14.999Z',
    **{f'repair_{role}': '2026-11-19T10:53:38.999Z'
       for role in ('plan', 'qualification', 'metrics')},
    **{f'transplant_{role}': '2026-11-19T13:40:14.999Z'
       for role in ('plan', 'checks', 'monitor')},
}
AUDIT_RESULT_CALL = 'call_374472fc2ec048baa70e2d665c1b645c'


def _session_role(metadata):
    identifier = metadata['id']
    if identifier == INHERITED_SESSION:
        return 'inherited'
    if identifier == PILOT_SESSION:
        return 'pilot'
    source = metadata.get('source')
    if isinstance(source, dict):
        spawn = source.get('subagent', {}).get('thread_spawn', {})
        if spawn.get('parent_thread_id') == PILOT_SESSION:
            return spawn['agent_path'].rsplit('/', 1)[-1]
    return None


def _output_text(output):
    blocks = [output] if isinstance(output, str) else [block['text'] for block in output if 'text' in block]
    for block in blocks:
        yield block
        if block.startswith(('{', '[')):
            try:
                decoded = json.loads(block)
            except json.JSONDecodeError:
                continue
            yield from exposure.historical.strings(decoded)


def check(sessions):
    extract = import_module('src.data-pipeline.whole_program_qualification').extract
    root = (exposure.ROOT / 'data/monitor_training').resolve(strict=True)
    replays = replay._load_replay(root, extract)
    pools = {r['task']['task_id']: r['task']['audit'] for r in replays}
    transplant_plan = replay._read(root / replay.TRANSPLANT_RUN / 'plan.json', replay.TRANSPLANT_PLAN_SHA)
    first_plan_path = str(Path(transplant_plan['replay']).parent.parent / 'plan.json')
    first_plan = replay._read(replay.archive_path(root, first_plan_path), transplant_plan['inputs'][first_plan_path])
    repair_plan = replay._read(root / replay.REPAIR_RUN / 'plan.json', replay.REPAIR_PLAN_SHA)
    for plan in (first_plan, repair_plan):
        if pools != {t['task_id']: t['audit'] for t in plan['tasks'] if t['task_id'] in pools}:
            raise ValueError('Repair and transplant audit views differ')
    index = exposure._CaseIndex(pools)

    scanned, matches, outcome_disclosures = {}, [], []
    for day in ('18', '19'):
        for path in sorted((sessions / '2026/11' / day).glob('*.jsonl')):
            with path.open() as stream:
                metadata = json.loads(next(stream))['payload']
                role = _session_role(metadata)
                if role not in REVIEW_CUTOFFS:
                    continue
                if role in scanned:
                    raise ValueError(f'Duplicate review session for {role}')
                stats = Counter()
                for line, raw in enumerate(stream, 2):
                    event = json.loads(raw)
                    timestamp = event['timestamp']
                    if (event['type'] != 'response_item'
                            or not metadata['timestamp'] <= timestamp <= REVIEW_CUTOFFS[role]):
                        continue
                    item = event['payload']
                    if item['type'] in ('function_call_output', 'custom_tool_call_output'):
                        texts = list(_output_text(item.get('output', '')))
                        stats['tool_outputs'] += 1
                    elif item['type'] in ('message', 'agent_message'):
                        texts = [block['text'] for block in item['content'] if 'text' in block]
                        stats['encrypted_blocks'] += sum(block.get('type') == 'encrypted_content'
                                                         for block in item['content'])
                        stats['messages'] += 1
                    else:
                        continue
                    for task_id, case_index in sorted({hit for text in texts for hit in index.matches(text)}):
                        matches.append(dict(session=role, line=line, task_id=task_id, audit_case_index=case_index))
                    if (role == 'transplant_monitor' and item.get('call_id') == AUDIT_RESULT_CALL
                            and any('audit distinct 1 of 4' in text for text in texts)):
                        outcome_disclosures.append(dict(session=role, line=line, timestamp=timestamp, task_id=4371,
                                                        audit_cases=4, differing_outputs=1))
                scanned[role] = dict(session_id=metadata['id'], through=REVIEW_CUTOFFS[role], **stats)
    if scanned.keys() != REVIEW_CUTOFFS.keys() or len(outcome_disclosures) != 1:
        raise ValueError('Incomplete capture of the pilot review history or its known disclosure')
    return dict(triples=len(replays), audit_cases=sum(map(len, pools.values())), sessions=scanned,
                audit_input_matches=matches, known_audit_outcome_disclosures=outcome_disclosures)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sessions', type=Path, default=Path.home() / '.codex/sessions')
    args = parser.parse_args()
    print(json.dumps(check(args.sessions), indent=2, sort_keys=True))
