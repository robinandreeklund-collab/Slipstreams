"""Audit timed Mistral verification widths against per-answer totals."""
import argparse
import json
from pathlib import Path
import re


def widths(log, uid, row):
    prefix = r'\[serve\] ' + re.escape(uid) + ': '
    counts = re.findall(prefix + r'(\d+) rounds, [\d.]+ words a round; windows of 1, 2, 4: '
                        r'(\d+), (\d+), (\d+); the copy (\d+) rounds', log)
    if len(counts) != 1 or re.findall(prefix + r'output-ids: (\w+)', log) != [row['signature'][3]]:
        raise ValueError(f'{uid}: inconsistent request ID')
    total, one, two, four, copies = map(int, counts[0])
    three = row.get("width3", 0)
    if row.get('fixed_depth') == 2:
        recorded = re.findall(prefix + r'width three rounds (\d+) of (\d+)', log)
        if recorded != [(str(total), str(total))]:
            raise ValueError(f'{uid}: inconsistent fixed depth')
        three = total
    def copied_rounds(label, width):
        entries = re.findall(prefix + label + r' rounds ([^\r\n]+)', log)
        if not entries:
            return 0
        mark = re.fullmatch(r'(\d+) kept ((?:\d+ ){' + str(width-1) + r'}\d+)', entries[0])
        if len(entries) != 1 or not mark or sum(map(int, mark[2].split())) != int(mark[1]):
            raise ValueError(f'{uid}: inconsistent {label} rounds')
        return int(mark[1])

    eight = copied_rounds('wide', 8)
    sixteen = copied_rounds('sixteen', 16)
    expected = {w: n for w, n in [(1, one), (2, two), (3, three), (4, four), (8, eight), (16, sixteen)] if n}
    if total != row['rounds'] or total != sum(expected.values()) or not 0 <= copies - eight - sixteen <= four:
        raise ValueError(f'{uid}: invalid window counts')
    bins = {}
    for line in re.findall(prefix + r'fork-width ([^\r\n]+)', log):
        match = re.fullmatch(r'width=(\d+) layers=(\d+) misses=(\d+) fetch_ns=(\d+) exposed_ns=(\d+)', line)
        if not match:
            raise ValueError(f'{uid}: malformed width counters')
        w, layers, misses, fetch, exposed = map(int, match.groups())
        if (w not in expected or w in bins or layers != expected[w] * 28
                or exposed > fetch or misses > layers * w * 10):
            raise ValueError(f'{uid}: invalid width {w}')
        bins[w] = dict(rounds=expected[w], copies={4: copies - eight - sixteen, 8: eight, 16: sixteen}.get(w, 0),
                       layers=layers, misses=misses, fetch_ns=fetch, exposed_ns=exposed)
    if set(bins) != set(expected) or any(
            sum(b[k] for b in bins.values()) != row['fork'][k]
            for k in ('layers', 'fetch_ns', 'exposed_ns')):
        raise ValueError(f'{uid}: widths disagree with fork totals')
    # The card totals also include work outside the 28 verification layers.
    if sum(b['misses'] for b in bins.values()) > row['fetch']['card_fetches']:
        raise ValueError(f'{uid}: too many verification misses')
    return bins


def analyze(root):
    rows = json.loads((root / 'verified.json').read_text('utf8'))
    variant = json.loads((root / 'manifest.json').read_text('utf8'))['variant']
    if variant not in ('matchedfork', 'matchedforkslot', 'matchedforkdepth', 'matchedforkgate', 'matchedforkfp8', 'matchedforkhistory'):
        raise ValueError('Expected a timed chat comparison')
    if not rows:
        raise ValueError('Empty run')
    results = []
    for arm in sorted({r['arm'] for r in rows}):
        log = (root / f'{arm}.stderr').read_text('utf8', errors='replace')
        requests = [json.loads(line) for line in (root / f'{arm}.jsonl').read_text('utf8').splitlines()]
        by_case = {r['case']: r for r in requests}
        verified = [r for r in rows if r['arm'] == arm]
        if (len(requests) != len(verified) or len({r['id'] for r in requests}) != len(verified)
                or len(by_case) != len(verified) or set(by_case) != {r['case'] for r in verified}):
            raise ValueError(f'{arm}: missing or duplicate request')
        for r in verified:
            req = by_case[r['case']]
            if req['request_sha'] != r['signature'][0] or req['wall'] != r['wall']:
                raise ValueError(f'{arm}: different request')
            timed = variant != 'matchedfork' or arm.endswith('-b')
            if ('width3' in r) != (variant == 'matchedforkhistory' or (variant == 'matchedforkgate' and arm.endswith('-b'))):
                raise ValueError(f'{arm}: missing or unexpected gate counters')
            if ('fork' in r) != timed:
                raise ValueError(f'{arm}: missing or unexpected timing')
            if r['case'] == 'warm' or not timed:
                continue
            bins = widths(log, req['id'], r)
            for w, b in bins.items():
                results.append(dict(arm=arm, case=r['case'], width=w,
                                    fetch_bytes=b['misses'] * r['fetch']['expert_bytes'], **b))
    if not results:
        raise ValueError('No timed requests')
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    print(json.dumps(analyze(parser.parse_args().root), indent=2))
