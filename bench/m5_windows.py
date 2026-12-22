"""Audit M5_PROFILE_WINDOWS bins against the existing per-request summary."""
import json
import re
import sys
from pathlib import Path


def windows(log, uid):
    prefix = r'\[serve\] ' + re.escape(uid) + ': '
    summary = re.findall(prefix + r'(\d+) rounds, ([\d.]+) words a round; windows of 1, 2, 4: '
                         r'(\d+), (\d+), (\d+); the copy (\d+) rounds', log)
    if len(summary) != 1:
        raise ValueError(f'{uid}: missing or duplicate summary')
    count, mean, w1, w2, w4, copied = summary[0]
    bins = {}
    for line in re.findall(prefix + r'window-profile (.+)', log):
        row = {k: (float(v) if k.endswith('_ms') else int(v))
               for k, v in (pair.split('=') for pair in line.split())}
        key = c, p, w = row['copy'], row['probe'], row['width']
        n, k, d = row['rounds'], row['words'], row['drafts']
        if (key in bins or c not in (0, 1) or p not in (0, 1) or w not in range(1, 5)
                or n <= 0 or not n <= k <= n * w or not 0 <= d <= 3 * n
                or (d != 0 if c else d < (w - 1) * n)
                or not 0 <= row['batch_ms'] <= row['total_ms']
                or not 0 <= row['proposal_ms'] <= row['total_ms']):
            raise ValueError(f'{uid}: invalid window bin {row}')
        bins[key] = row
    rows = list(bins.values())
    if (sum(b['rounds'] for b in rows) != int(count) or not rows
            or sum(b['rounds'] for b in rows if b['copy']) != int(copied)
            or any(sum(b['rounds'] for b in rows if b['width'] == w) != int(target)
                   for w, target in [(1, w1), (2, w2), (4, w4)])
            or abs(sum(b['words'] for b in rows) / int(count) - float(mean)) > .005001):
        raise ValueError(f'{uid}: window totals disagree')
    return rows


def analyze(root):
    verified = json.loads((root / 'verified.json').read_text(encoding='utf8'))
    variant = json.loads((root / 'manifest.json').read_text(encoding='utf8'))['variant']
    expected = {'warm', 'conv', 'prose', 'struct', '32k'}
    if variant.startswith(('matchedone384','matchedpause384','matchedslot384')):
        expected.update(('16k', '32k-alt'))
    result = []
    for arm in ('full-a', 'full-b', '16-a', '16-b'):
        log = (root / f'{arm}.stderr').read_text(encoding='utf8', errors='replace')
        cases = {v['case']: v for v in verified if v['arm'] == arm}
        if set(cases) != expected:
            raise ValueError(f'{arm}: missing verified cases')
        for line in (root / f'{arm}.jsonl').read_text(encoding='utf8').splitlines():
            raw = json.loads(line)
            v = cases.pop(raw['case'])
            if v['signature'][0] != raw['request_sha'] or v['tokens'] != raw['usage']['completion_tokens']:
                raise ValueError(f'{arm}: request mismatch')
            result.append(dict(arm=arm, case=v['case'], speed=v['speed'], peak=v['peak'],
                               bins=windows(log, raw['id'])))
        if cases:
            raise ValueError(f'{arm}: missing raw requests')
    return result


if __name__ == '__main__':
    print(json.dumps(analyze(Path(sys.argv[1])), indent=2))
