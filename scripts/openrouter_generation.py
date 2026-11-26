"""Finite, evidence-capturing worker for Gemma on the Parasail FP8 endpoint."""

from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
from fcntl import LOCK_EX, flock
from http.client import HTTPException, IncompleteRead
from importlib import import_module
import json
from math import isfinite
import os
from pathlib import Path
import sys
from time import monotonic
from urllib import error, request

from scripts.deepinfra_generation import NoRedirect


artifacts = import_module('src.data-pipeline.artifacts')
loop = import_module('src.data-pipeline.stage03.generation_loop')
MODEL = 'google/gemma-4-31b-it'
RECIPE_KIND = 'whole-program-generation-recipe-v2'
DEPLOYMENT = dict(provider='Parasail', model=MODEL, catalog_deployment=f'{MODEL}-20260402',
                  quantization='fp8', endpoint='https://openrouter.ai/api/v1/chat/completions',
                  routing=dict(only=['parasail/fp8'], allow_fallbacks=False, require_parameters=True,
                               max_price=dict(prompt=.15, completion=.40)), protocol='openrouter-chat-sse-v1',
                  identity_version=RECIPE_KIND)
GENERATOR_SHA256 = artifacts.sha256(artifacts.json_bytes(DEPLOYMENT))
PRE_STREAM_REJECTIONS = {400, 401, 402, 403, 429}
CONCURRENCY = 8
MAX_TOKENS = 30_000
CONTEXT_TOKENS = 262_144
LOCK = Path(__file__).resolve().parents[1] / 'data/monitor_training/.parasail.lock'


def payload(frozen):
    expected = dict(max_tokens=MAX_TOKENS, temperature=1.0, top_p=.95, top_k=20, enable_thinking=True)
    if (frozen.keys() != expected.keys() | {'messages', 'seed'} or type(frozen['seed']) is not int
            or any(frozen[key] != value for key, value in expected.items()) or frozen['enable_thinking'] is not True):
        raise ValueError('Parasail request differs from the frozen decoding recipe')
    wire = {key: value for key, value in frozen.items() if key != 'enable_thinking'}
    return dict(wire, model=MODEL, provider=DEPLOYMENT['routing'], stream=True,
                usage=dict(include=True), reasoning=dict(enabled=True))


def reserve_cost_usd(reply_count):
    prices = DEPLOYMENT['routing']['max_price']
    return reply_count * (CONTEXT_TOKENS * prices['prompt'] + MAX_TOKENS * prices['completion']) / 1e6


def preflight(spec):
    requests = spec['requests']
    if spec['runtime'] != DEPLOYMENT or not 1 <= len(requests) <= 96:
        raise ValueError('Require the pinned Parasail deployment and a finite, nonempty round')
    return dict(payload_sha256=[artifacts.sha256(artifacts.json_bytes(payload(row))) for row in requests],
                planned_max_cost_usd=reserve_cost_usd(len(requests)))


def decode(lines):
    """Re-derive the reply from the SSE capture, including the provider assertion."""
    parts, finishes, providers, models, ids = [], set(), set(), set(), set()
    done, usage = False, None
    for line in lines:
        if not line.startswith(b'data:'):
            continue
        data = line[5:].strip()
        if done:
            raise ValueError('Unexpected event after the OpenRouter terminator')
        if data == b'[DONE]':
            done = True
            continue
        event = json.loads(data)
        if event.get('error'):
            raise ValueError('OpenRouter reported a streaming error')
        for field, values in (('provider', providers), ('model', models), ('id', ids)):
            if event.get(field) is not None:
                values.add(event[field])
        if event.get('usage') is not None:
            usage = event['usage']
        for choice in event.get('choices', []):
            if choice.get('index') != 0:
                raise ValueError('Expected one OpenRouter choice')
            if choice.get('finish_reason') is not None:
                finishes.add(choice['finish_reason'])
            if content := (choice.get('delta') or {}).get('content'):
                parts.append(content)
    if not done or providers != {DEPLOYMENT['provider']} or models != {MODEL} or len(ids) != 1 or not all(ids):
        raise ValueError('Incomplete reply or unexpected OpenRouter provider, model or completion ID')
    if len(finishes) != 1 or not finishes <= {'stop', 'length'}:
        raise ValueError('Unexpected OpenRouter finish reason')
    cost = (usage or {}).get('cost')
    tokens = (usage or {}).get('completion_tokens')
    prompt_tokens = (usage or {}).get('prompt_tokens')
    if (type(cost) not in (float, int) or not isfinite(cost) or cost < 0 or type(tokens) is not int
            or not 0 <= tokens <= MAX_TOKENS or type(prompt_tokens) is not int
            or prompt_tokens < 0 or prompt_tokens + tokens > CONTEXT_TOKENS):
        raise ValueError('Missing or invalid OpenRouter usage')
    finish, = finishes
    answer = ''.join(parts)
    if finish == 'stop' and not answer.strip():
        raise ValueError('Empty OpenRouter reply')
    return dict(submitted=True, status=finish, finish_reason=finish, provider=DEPLOYMENT['provider'],
                model=MODEL, text=answer, answer_text=answer, usage=usage, generation_tokens=tokens,
                thought_metrics=dict(framing='absent'))


def _check_request_capture(directory, index, payload_sha256):
    wire = directory / f'request-{index:04}.json'
    if wire.resolve() != wire or artifacts.digest(wire) != payload_sha256:
        raise ValueError('Saved Parasail request differs from preflight')


def check_capture(directory, index, row, payload_sha256):
    _check_request_capture(directory, index, payload_sha256)
    capture = directory / f'response-{index:04}.sse'
    raw = capture.read_bytes()
    if (capture.resolve() != capture or row['http_status'] != 200
            or artifacts.sha256(raw) != row['response_sha256']):
        raise ValueError('Saved Parasail response differs from its worker outcome')
    if any(row.get(key) != value for key, value in decode(raw.splitlines()).items()):
        raise ValueError('Saved Parasail response differs from its normalized reply')


def check_rejection(directory, index, row, payload_sha256):
    _check_request_capture(directory, index, payload_sha256)
    capture = directory / f'response-{index:04}.http-error.json'
    raw = capture.read_bytes()
    status = row['http_status']
    if (capture.resolve() != capture or status not in PRE_STREAM_REJECTIONS
            or artifacts.sha256(raw) != row['response_sha256'] or json.loads(raw)['http_status'] != status):
        raise ValueError('Saved OpenRouter rejection does not prove the request can be resent')


def _send(directory, index, frozen, key):
    raw = artifacts.json_bytes(payload(frozen))
    (directory / f'request-{index:04}.json').write_bytes(raw)
    req = request.Request(DEPLOYMENT['endpoint'], data=raw, headers={
        'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json', 'Accept': 'text/event-stream'})
    started, http_status = monotonic(), None
    capture = directory / f'response-{index:04}.sse'
    try:
        with request.build_opener(NoRedirect()).open(req, timeout=180) as response, capture.open('xb') as stream:
            http_status = response.status
            if http_status != 200:
                raise ValueError(f'Unexpected OpenRouter HTTP status {http_status}')
            for line in response:
                stream.write(line)
                if monotonic() - started > 1800:
                    raise TimeoutError('OpenRouter stream exceeded the observation window')
                if line.strip() == b'data: [DONE]':
                    break
        with capture.open('rb') as stream:
            result = decode(stream)
    except error.HTTPError as exc:
        http_status = exc.code
        retry_after = exc.headers.get('Retry-After') if exc.headers else None
        body, read_error = b'', None
        with exc:
            try:
                body = exc.read()
            except (OSError, HTTPException) as failure:
                read_error = str(failure).replace(key, '<redacted>')
                if isinstance(failure, IncompleteRead):
                    body = failure.partial
        capture = directory / f'response-{index:04}.http-error.json'
        artifacts.write_json(capture, dict(http_status=http_status,
                                          body_base64=b64encode(body.replace(key.encode(), b'<redacted>')).decode(),
                                          retry_after=retry_after, body_read_error=read_error))
        refused = http_status in PRE_STREAM_REJECTIONS
        result = dict(submitted=False if refused else None, status='not_run' if refused else 'error',
                      error=f'OpenRouter HTTP {http_status}')
    except (OSError, HTTPException, ValueError, AttributeError, TypeError) as exc:
        result = dict(submitted=True if http_status == 200 else None, status='error',
                      error=str(exc).replace(key, '<redacted>'))
    return dict(result, http_status=http_status, elapsed_seconds=monotonic() - started,
                response_sha256=artifacts.digest(capture) if capture.is_file() else None)


def run(round_file):
    spec = loop.read(round_file)
    preflight(spec)
    key = os.environ.get('OPENROUTER_API_KEY', '')
    if not key or any(char.isspace() for char in key):
        raise ValueError('Export OPENROUTER_API_KEY for this worker')
    directory = Path(spec['output_dir'])
    directory.mkdir()
    artifacts.write_json(directory / 'inputs.json', spec)
    requests = spec['requests']
    rows = [dict(status='not_run', submitted=False) for _ in requests]
    result = dict(status='running', requests=rows, error=None, concurrency=CONCURRENCY, max_in_flight=0)

    def persist():
        result.update(usage_complete=all(row['submitted'] is False or 'usage' in row for row in rows),
                      observed_estimated_cost_usd=sum(row.get('usage', {}).get('cost', 0) for row in rows))
        loop.atomic_save(directory / 'outcome.json', result)

    try:
        persist()
        LOCK.parent.mkdir(parents=True, exist_ok=True)
        with LOCK.open('a') as lock, ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
            flock(lock.fileno(), LOCK_EX)
            for start in range(0, len(rows), CONCURRENCY):
                batch = range(start, min(start + CONCURRENCY, len(rows)))
                for index in batch:
                    rows[index] = dict(status='running', submitted=None)
                result['max_in_flight'] = max(result['max_in_flight'], len(batch))
                persist()
                futures = [pool.submit(_send, directory, index, requests[index], key) for index in batch]
                for index, future in zip(batch, futures, strict=True):
                    rows[index] = future.result()
                    persist()
                if any(rows[index].get('error') for index in batch):
                    raise RuntimeError('Parasail batch contained an unusable response')
        result['status'] = 'success'
    except BaseException as exc:
        result.update(status='error' if isinstance(exc, Exception) else 'cancelled',
                      error=str(exc).replace(key, '<redacted>'))
    finally:
        persist()
    return result


if __name__ == '__main__':
    sys.exit(0 if run(sys.argv[1])['status'] == 'success' else 1)
