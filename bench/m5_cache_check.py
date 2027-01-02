"""Serial regression checks for the Mistral speculative prompt caches.

Start an external --spec server on 127.0.0.1:8298 with default --long-read
threshold 384 and prompt batch maximum 128 (the default). Use the same model,
other flags and sampling configuration for both runs. First leave M5_REPEAT_CACHE,
M5_APPEND_CACHE and M5_PREFIX_ANCHOR unset and run:

    python bench/m5_cache_check.py record baseline.json

Then restart with M5_REPEAT_CACHE=1, M5_APPEND_CACHE=1 and M5_PREFIX_ANCHOR=1:

    python bench/m5_cache_check.py check baseline.json

For --mode branch also set M5_BRANCH_CACHE=1. For --mode two add M5_TWO_ANCHORS=1 as well.
For intermediate variants specify --mode repeat or --mode append in check;
these require only the corresponding cache flags. This script never starts,
stops or configures the server. `selftest` checks the offline request plan.
Timing fields are recorded but excluded from equality checks. Exact response
text hashes, token counts, finish reason, cached_tokens and DONE are checked.
"""

import argparse
import hashlib
import http.client
import json
from pathlib import Path

HOST = '127.0.0.1'
PORT = 8298
MODES = ('repeat', 'append', 'anchor', 'branch', 'two')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def ids(start, stride, count):
    return [start + (stride * i + 17) % 7000 for i in range(count)]


def plan():
    a = ids(1000, 37, 257)
    b = ids(12000, 53, 1025)
    changed = a.copy()
    changed[255] = 9001
    cases = []

    def add(label, prompt, expected, max_tokens=7, temperature=0, branch=None, two=None):
        expected = (*expected, expected[2] if branch is None else branch)
        expected = (*expected, expected[-1] if two is None else two)
        body = dict(prompt=prompt, max_tokens=max_tokens, temperature=temperature,
                    seed=1729, top_k=20, top_p=0.95, stream=True,
                    stream_options={'include_usage': True})
        cases.append(dict(label=label, body=body, expected=dict(zip(MODES, expected))))

    add('base128', a[:128], (0, 0, 0))
    add('repeat128-truncate1', a[:128], (128, 128, 128), max_tokens=1)
    add('append192', a[:192], (0, 128, 128))
    add('anchor256', a[:256], (0, 0, 128))
    add('changed-last-extended257', changed, (0, 0, 0), two=128)
    add('shorter128', a[:128], (0, 0, 0))
    add('seeded128', a[:128], (128, 128, 128), temperature=0.7)
    add('seeded-repeat128', a[:128], (128, 128, 128), temperature=0.7)
    add('seeded-truncate2', a[:128], (128, 128, 128), max_tokens=2, temperature=0.7)
    add('seeded-append192', a[:192], (0, 128, 128), temperature=0.7)
    add('small80', a[:80], (0, 0, 0))
    add('small96-anchor', a[:96], (0, 0, 64))
    add('edit-after64', a[:64] + [9002] + a[65:96], (0, 0, 0), branch=64)
    add('shorten81', a[:81], (0, 0, 0), branch=64)
    add('incompatible128', a[:128], (0, 0, 0))
    add('extend193', a[:193], (0, 128, 128))
    add('edit-before128', a[:127] + [9002] + a[128:193], (0, 0, 0))
    add('reset193', a[:193], (0, 0, 0))
    add('edit-at128', a[:128] + [9002] + a[129:193], (0, 0, 0), branch=128)
    add('shorten129', a[:129], (0, 0, 0), branch=128)
    add('no-suffix128', a[:128], (0, 0, 0))
    add('near383', b[:383], (0, 0, 0))
    add('edit-at256', b[:256] + [9002] + b[257:383], (0, 0, 0), temperature=0.7, branch=256)
    add('repeat-edit383', b[:256] + [9002] + b[257:383], (383, 383, 383), temperature=0.7)
    add('edit-middle', b[:170] + [9001] + b[171:383], (0, 0, 0), two=128)
    add('shorten-middle', b[:160], (0, 0, 0), two=128)
    add('extend-after-shorten', b[:383], (0, 0, 128))
    add('change-before-early', b[:127] + [9001] + b[128:383], (0, 0, 0))
    add('reject-stale-early', b[:383], (0, 0, 0))
    add('wide384', b[:384], (0, 0, 0))
    add('wide384-repeat', b[:384], (384, 384, 384))
    add('wide1024', b[:1024], (0, 0, 0))
    add('wide1024-repeat', b[:1024], (1024, 1024, 1024))
    add('wide1025', b, (0, 0, 0))
    add('wide1025-repeat', b, (1025, 1025, 1025))
    return cases


def cold_boundaries(length):
    boundaries = []
    position = 0
    while position < length:
        width = 128
        while width > length - position:
            width //= 2
        position += width
        boundaries.append(position)
    return boundaries


def selftest(cases):
    previous = []
    for case in cases:
        prompt = case['body']['prompt']
        require(all(0 <= token < 262144 for token in prompt), 'Invalid token ID')
        expected = [0, 0, 0]
        if previous == prompt:
            expected = [len(prompt)] * 3
        elif 0 < len(previous) < len(prompt) < 384 and prompt[:len(previous)] == previous:
            old = cold_boundaries(len(previous))
            new = cold_boundaries(len(prompt))
            if new[:len(old)] == old:
                expected[1:] = [len(previous)] * 2
            else:
                anchor = len(previous) // 128 * 128 or old[0]
                prefix = old[:old.index(anchor) + 1]
                if new[:len(prefix)] == prefix:
                    expected[2] = anchor
        reuse = expected[2]
        if not reuse and 0 < len(previous) < 384 and len(prompt) < 384:
            boundary = len(previous) // 128 * 128 or cold_boundaries(len(previous))[0]
            if (boundary < len(prompt) and boundary in cold_boundaries(len(prompt))
                    and previous[:boundary] == prompt[:boundary]):
                reuse = boundary
        expected.append(reuse)
        early = 128 <= len(previous) < 384 and 128 < len(prompt) < 384 and previous[:128] == prompt[:128]
        expected.append(reuse or (128 if early else 0))
        require(case['expected'] == dict(zip(MODES, expected)), f"Offline cache plan mismatch: {case['label']}")
        previous = prompt


def request(case):
    body = case['body']
    conn = http.client.HTTPConnection(HOST, PORT, timeout=180)
    parts, finishes = [], []
    usage = None
    done = False
    request_id = None
    try:
        conn.request('POST', '/v1/completions', json.dumps(body), {'Content-Type': 'application/json'})
        response = conn.getresponse()
        require(response.status == 200, f'HTTP {response.status}: {response.read(500)!r}' if response.status != 200 else '')
        for line in response:
            line = line.strip()
            if not line:
                continue
            require(line.startswith(b'data: '), f'Unexpected SSE line: {line[:100]!r}')
            require(not done, 'Received SSE data after DONE')
            if line == b'data: [DONE]':
                done = True
                continue
            event = json.loads(line[6:])
            if event.get('id') is not None:
                if request_id is None:
                    request_id = event['id']
                require(event['id'] == request_id, 'Request ID changed during stream')
            if event.get('usage') is not None:
                require(usage is None, 'Multiple usage records')
                usage = event['usage']
            for choice in event.get('choices', []):
                require(choice.get('index', 0) == 0, 'Unexpected choice index')
                text = choice.get('text')
                if text is not None:
                    require(isinstance(text, str), 'Malformed choice text')
                    parts.append(text)
                if choice.get('finish_reason') is not None:
                    finishes.append(choice['finish_reason'])
    finally:
        conn.close()
    require(done and usage is not None, 'Missing DONE or usage')
    require(len(finishes) == 1 and finishes[0] in ('length', 'stop'), f'Unexpected finish reasons: {finishes}')
    n = len(body['prompt'])
    generated = usage['completion_tokens']
    require(usage['prompt_tokens'] == n and isinstance(generated, int) and 0 < generated <= body['max_tokens'], 'Invalid usage token counts')
    require(usage['total_tokens'] == n + generated, 'Invalid total_tokens')
    require(finishes[0] != 'length' or generated == body['max_tokens'], 'Truncated length completion')
    cached = usage['prompt_tokens_details']['cached_tokens']
    require(type(cached) is int and 0 <= cached <= n, 'Invalid cached_tokens')
    return dict(label=case['label'], request=body, sha256=hashlib.sha256(''.join(parts).encode('utf-8')).hexdigest(),
                finish_reason=finishes[0], done=done, usage=usage)


def compare(actual, baseline):
    require(actual['request'] == baseline['request'] and actual['label'] == baseline['label'], 'Baseline request plan differs')
    for key in ('sha256', 'finish_reason', 'done'):
        require(actual[key] == baseline[key], f'Different {key}: {actual[key]} vs {baseline[key]}')
    for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
        require(actual['usage'][key] == baseline['usage'][key], f'Different usage.{key}')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    record = commands.add_parser('record')
    record.add_argument('baseline', type=Path)
    check = commands.add_parser('check')
    check.add_argument('baseline', type=Path)
    check.add_argument('--mode', choices=MODES, default='anchor')
    commands.add_parser('selftest')
    args = parser.parse_args()
    cases = plan()
    selftest(cases)
    if args.command == 'selftest':
        print(f'Offline plan passed ({len(cases)} serial requests)')
        return
    baseline = None
    if args.command == 'record':
        require(not args.baseline.exists(), f'Baseline already exists: {args.baseline}')
    else:
        data = json.loads(args.baseline.read_text(encoding='utf-8'))
        require(data.get('version') == 1, 'Unknown baseline version')
        baseline = data['responses']
        require(len(baseline) == len(cases), 'Wrong baseline request count')
        for case, ref in zip(cases, baseline):
            require(ref['label'] == case['label'] and ref['request'] == case['body'], 'Wrong baseline request plan')
            require(ref['usage']['prompt_tokens_details']['cached_tokens'] == 0, 'Baseline used a prompt cache')
    responses = []
    for i, case in enumerate(cases):
        try:
            result = request(case)
            actual = result['usage']['prompt_tokens_details']['cached_tokens']
            expected = case['expected'][args.mode] if baseline is not None else 0
            require(actual == expected, f'cached_tokens={actual}, expected {expected}')
            if baseline is not None:
                compare(result, baseline[i])
            responses.append(result)
            print(f"{case['label']}: cached={actual}, generated={result['usage']['completion_tokens']}, finish={result['finish_reason']}, sha256={result['sha256'][:16]}", flush=True)
        except Exception as error:
            raise SystemExit(f"{case['label']}: {error}") from error
    if baseline is None:
        with args.baseline.open('x', encoding='utf-8') as file:
            json.dump(dict(version=1, responses=responses), file, indent=2)
            file.write('\n')
        print(f'Recorded {len(responses)} responses in {args.baseline}')
    else:
        print(f'PASS: {len(responses)} responses match baseline and expected {args.mode} cache behavior')


if __name__ == '__main__':
    main()
