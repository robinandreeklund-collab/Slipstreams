"""Black-box Mistral two-slot regression. Start the server yourself on port 8298,
with ENGINE_CTX=2048, --no-long-read, and without --spec. Set --slots 1, run
`python bench/m5_slots_check.py record baseline.json`, restart with --slots 2,
then run `python bench/m5_slots_check.py check baseline.json`.

Only synthetic inputs are used. Baseline JSON contains request fingerprints and
per-channel response digests, never generated text. Check performs two paired
streams, cancellation with an unaffected survivor, and three-request queue refill.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import hashlib
import http.client
import json
from pathlib import Path
import threading
import time

HOST, PORT = '127.0.0.1', 8298
CTX = 2048
REQUEST_TIMEOUT = 120
FIRST_TIMEOUT = 30
BARRIER_TIMEOUT = 10
INFO_TIMEOUT = 10


def require(condition, message):
    if not condition:
        raise ValueError(message)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')


def cases():
    def raw(count, stride, base):
        return [1000 + (base + stride * i) % 7001 for i in range(count)]

    def case(name, endpoint, payload, tokens, temperature):
        body = dict(payload, max_tokens=tokens, temperature=temperature, seed=1729,
                    top_k=20, top_p=0.95, stream=True, stream_options={'include_usage': True})
        return {'name': name, 'endpoint': endpoint, 'body': body}

    return {
        'raw48': case('raw48', '/v1/completions', {'prompt': raw(48, 37, 17), 'ignore_eos': True}, 96, 0),
        'raw155': case('raw155', '/v1/completions', {'prompt': raw(155, 61, 1901), 'ignore_eos': True}, 128, 0.7),
        'chat96': case('chat96', '/v1/chat/completions', {
            'messages': [{'role': 'user', 'content': 'Write a numbered list of forty practical uses of a garden. Use one descriptive sentence for each item.'}],
            'reasoning_effort': 'low'}, 96, 0),
        'chat128': case('chat128', '/v1/chat/completions', {
            'messages': [{'role': 'user', 'content': 'Continue a fictional story about a mathematician on a train. Describe the journey and the scenery in several detailed paragraphs.'}],
            'reasoning_effort': 'low'}, 128, 0.7),
    }


def info(expected_slots):
    conn = http.client.HTTPConnection(HOST, PORT, timeout=INFO_TIMEOUT)
    try:
        conn.request('GET', '/v1/info')
        response = conn.getresponse()
        require(response.status == 200, f'/v1/info HTTP {response.status}')
        value = json.loads(response.read())
    finally:
        conn.close()
    require(value.get('family') == 'mistral5', 'Expected Mistral 5 server')
    require(value.get('context') == CTX, f'Expected context {CTX}')
    require(value.get('slots') == expected_slots, f'Expected --slots {expected_slots}, reported {value.get("slots")}')
    require(value.get('drafter') is False, 'Expected non-spec server (drafter=false)')
    return value.get('model')


@dataclass
class Signal:
    first_ready: threading.Event = field(default_factory=threading.Event)
    done_ready: threading.Event = field(default_factory=threading.Event)
    start: float = 0.0
    first: float = 0.0
    done: float = 0.0
    cancelled: float = 0.0


def request(case, signal, gate=None, cancel=None):
    body = case['body']
    digests = {key: hashlib.sha256() for key in ('content', 'reasoning')}
    lengths = dict(content=0, reasoning=0)
    usage, finish, request_id = None, None, None
    response = None
    conn = http.client.HTTPConnection(HOST, PORT, timeout=REQUEST_TIMEOUT)
    try:
        if gate is not None:
            gate.wait(timeout=BARRIER_TIMEOUT)
        signal.start = time.monotonic()
        conn.request('POST', case['endpoint'], json.dumps(body), {'Content-Type': 'application/json'})
        response = conn.getresponse()
        require(response.status == 200, f'{case["name"]}: HTTP {response.status}')
        for line in response:
            now = time.monotonic()
            require(now - signal.start <= REQUEST_TIMEOUT, f'{case["name"]}: total time limit reached')
            if cancel is not None and signal.first_ready.is_set() and cancel.is_set():
                signal.cancelled = now
                return None  # intentionally close the socket without waiting for DONE
            line = line.strip()
            if not line:
                continue
            require(line.startswith(b'data: '), f'{case["name"]}: malformed SSE line')
            require(not signal.done_ready.is_set(), f'{case["name"]}: data after DONE')
            if line == b'data: [DONE]':
                signal.done = now
                signal.done_ready.set()
                continue
            event = json.loads(line[6:])
            if event.get('id') is not None:
                request_id = request_id or event['id']
                require(event['id'] == request_id, 'Request ID changed inside a stream')
            if event.get('usage') is not None:
                require(usage is None, 'Duplicate usage record')
                usage = event['usage']
            for choice in event.get('choices', []):
                require(choice.get('index', 0) == 0, 'Unexpected choice index')
                if choice.get('finish_reason') is not None:
                    require(finish is None, 'Duplicate finish reason')
                    finish = choice['finish_reason']
                if case['endpoint'] == '/v1/completions':
                    channels = {'content': choice.get('text') or '', 'reasoning': ''}
                else:
                    delta = choice.get('delta') or {}
                    require(not delta.get('tool_calls'), 'Unexpected tool call')
                    channels = {'content': delta.get('content') or '', 'reasoning': delta.get('reasoning_content') or ''}
                for key, text in channels.items():
                    require(isinstance(text, str), f'Malformed {key} channel')
                    if text:
                        if not signal.first_ready.is_set():
                            signal.first = now
                            signal.first_ready.set()
                        encoded = text.encode('utf-8')
                        digests[key].update(encoded)
                        lengths[key] += len(encoded)
    finally:
        if response is not None:
            response.close()
        conn.close()
    require(signal.first_ready.is_set(), f'{case["name"]}: no reasoning or content observed')
    require(signal.done_ready.is_set() and usage is not None, f'{case["name"]}: missing DONE or usage')
    require(finish in ('length', 'stop'), f'{case["name"]}: unexpected finish reason')
    prompt, completion, total = (usage[key] for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'))
    require(all(type(n) is int for n in (prompt, completion, total)), 'Invalid usage types')
    require(prompt > 0 and 0 < completion <= body['max_tokens'] and total == prompt + completion <= CTX, 'Invalid usage counts')
    if 'prompt' in body:
        require(prompt == len(body['prompt']), 'Raw prompt token count mismatch')
    require(finish != 'length' or completion == body['max_tokens'], 'Incomplete length-limited response')
    cached = usage.get('prompt_tokens_details', {}).get('cached_tokens', 0)
    require(cached == 0, 'Unexpected prompt cache hit')
    return {'request_sha256': hashlib.sha256(canonical(case)).hexdigest(),
            'content_sha256': digests['content'].hexdigest(), 'reasoning_sha256': digests['reasoning'].hexdigest(),
            'content_bytes': lengths['content'], 'reasoning_bytes': lengths['reasoning'],
            'finish_reason': finish, 'usage': {'prompt_tokens': prompt, 'completion_tokens': completion,
                                               'total_tokens': total, 'cached_tokens': cached}}


def compare(case, result, baseline):
    expected = baseline[case['name']]
    for key in expected:
        require(result.get(key) == expected[key], f'{case["name"]}: baseline mismatch in {key}')


def overlap(a, b):
    require(a.first and b.first and a.done and b.done and max(a.first, b.first) < min(a.done, b.done),
            'No overlap: both streams must show reasoning/content before either DONE')


def throughput(label, signals, results):
    tokens = sum(r['usage']['completion_tokens'] for r in results)
    elapsed = max(s.done for s in signals) - min(s.start for s in signals)
    require(elapsed > 0, 'Invalid client wall time')
    print(f'{label}: {tokens} completed tokens, {elapsed:.3f}s client wall, aggregate {tokens / elapsed:.2f} tok/s', flush=True)


def pair(executor, label, work, baseline):
    gate = threading.Barrier(2)
    signals = [Signal(), Signal()]
    futures = [executor.submit(request, case, signal, gate) for case, signal in zip(work, signals)]
    results = [f.result(timeout=REQUEST_TIMEOUT + 10) for f in futures]
    overlap(*signals)
    for case, result in zip(work, results):
        compare(case, result, baseline)
    throughput(label, signals, results)


def wait_first(signal, future, label):
    if not signal.first_ready.wait(timeout=FIRST_TIMEOUT):
        if future.done():
            future.result()
        raise ValueError(f'{label}: first content/reasoning timeout')


def cancellation(executor, case, survivor, baseline):
    victim = {**case, 'body': {**case['body'], 'max_tokens': 512}}
    gate, stop = threading.Barrier(2), threading.Event()
    v, s = Signal(), Signal()
    vf = executor.submit(request, victim, v, gate, stop)
    sf = executor.submit(request, survivor, s, gate)
    try:
        wait_first(v, vf, 'cancel victim')
        wait_first(s, sf, 'cancel survivor')
        require(not v.done_ready.is_set() and not s.done_ready.is_set(), 'Cancellation pair did not overlap')
    finally:
        stop.set()
    require(vf.result(timeout=REQUEST_TIMEOUT + 10) is None and v.cancelled > 0, 'Victim was not cancelled')
    result = sf.result(timeout=REQUEST_TIMEOUT + 10)
    require(v.cancelled < s.done, 'Survivor ended before cancellation')
    compare(survivor, result, baseline)
    throughput('cancellation survivor', [s], [result])


def queue_refill(executor, work, baseline):
    gate = threading.Barrier(2)
    signals = [Signal(), Signal(), Signal()]
    futures = [executor.submit(request, case, signal, gate) for case, signal in zip(work[:2], signals)]
    for i in range(2):
        wait_first(signals[i], futures[i], f'queue initial {i}')
    require(not any(s.done_ready.is_set() for s in signals[:2]), 'No two live streams at queue submission')
    futures.append(executor.submit(request, work[2], signals[2]))
    results = [future.result(timeout=REQUEST_TIMEOUT + 10) for future in futures]
    overlap(*signals[:2])
    require(signals[2].start < min(s.done for s in signals[:2]), 'Third request was not submitted while both slots were live')
    for case, result in zip(work, results):
        compare(case, result, baseline)
    print('queue refill: third request started answering before other slot drained' if signals[2].first < max(s.done for s in signals[:2])
          else 'queue refill: third answer arrived after the first two drained', flush=True)
    throughput('queue refill', signals, results)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mode', choices=('record', 'check'))
    parser.add_argument('baseline', type=Path)
    args = parser.parse_args()
    work = cases()
    if args.mode == 'record':
        require(not args.baseline.exists(), f'Baseline already exists: {args.baseline}')
        model = info(1)
        recorded = {}
        signals = []
        for name, case in work.items():
            signal = Signal()
            recorded[name] = request(case, signal)
            signals.append(signal)
            print(f'{name}: baseline OK ({recorded[name]["usage"]["completion_tokens"]} tokens)', flush=True)
        throughput('serial baseline', signals, list(recorded.values()))
        with args.baseline.open('x', encoding='utf-8') as file:
            json.dump({'version': 1, 'model': model, 'responses': recorded}, file, indent=2)
            file.write('\n')
        print(f'Recorded {len(recorded)} responses in {args.baseline}')
        return
    stored = json.loads(args.baseline.read_text(encoding='utf-8'))
    require(stored.get('version') == 1, 'Unknown baseline version')
    baseline = stored['responses']
    require(set(baseline) == set(work), 'Baseline has wrong case names')
    for name, case in work.items():
        require(baseline[name]['request_sha256'] == hashlib.sha256(canonical(case)).hexdigest(), f'{name}: baseline uses a different request plan')
    require(info(2) == stored['model'], 'Server model differs from baseline')
    with ThreadPoolExecutor(max_workers=3) as executor:
        pair(executor, 'raw pair', [work['raw48'], work['raw155']], baseline)
        pair(executor, 'chat pair', [work['chat96'], work['chat128']], baseline)
        cancellation(executor, work['raw48'], work['chat128'], baseline)
        queue_refill(executor, [work['raw48'], work['raw155'], work['chat96']], baseline)
    print('PASS: overlap, exact digests and usage, cancellation, and queue refill')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, KeyError, OSError, TimeoutError) as error:
        raise SystemExit(f'FAIL: {error}') from error
