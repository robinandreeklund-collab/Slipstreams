"""Join verified, uninstrumented Swedish chat pairs to matching token boundaries."""
import argparse
import json
import re
from pathlib import Path
from statistics import mean

ARMS = ('16-a', '16-b', 'full-a', 'full-b')
CASES = {'warm', *(f'{name}{i}' for name in ('kort', 'lang') for i in range(5))}


def load(root, mode):
    meta = json.loads((root / 'manifest.json').read_text('utf8'))
    rows = json.loads((root / 'verified.json').read_text('utf8'))
    keys = {(r['arm'], r['case']) for r in rows}
    if (meta['mode'] != mode or len(rows) != len(keys)
            or keys != {(a, c) for a in ARMS for c in CASES}):
        raise ValueError(f'Incomplete or incorrect run: {root}')
    return meta, rows


def window_counts(root, arm, group):
    """Count verified widths, separating width-four copies from MTP."""
    raw = [json.loads(line) for line in (root / f'{arm}.jsonl').read_text('utf8').splitlines()]
    requests = {r['case']: r for r in raw}
    if set(requests) != CASES or len(requests) != len(raw) or len({r['id'] for r in raw}) != len(raw):
        raise ValueError(f'Invalid request list for {arm}')
    log = (root / f'{arm}.stderr').read_text('utf8', errors='replace')
    out = {}
    for r in group:
        case = r['case']
        req = requests[case]
        prefix = r'\[serve\] ' + re.escape(req['id']) + ': '
        found = re.findall(prefix + r'(\d+) rounds, [\d.]+ words a round; windows of 1, 2, 4: '
                           r'(\d+), (\d+), (\d+); the copy (\d+) rounds', log)
        if (len(found) != 1 or req['request_sha'] != r['signature'][0]
                or re.findall(prefix + r'output-ids: (\w+)', log) != [r['signature'][3]]
                or req['wall'] != r['wall'] or req['first_visible'] != r['text']):
            raise ValueError(f'Cannot match round summary for {arm} {case}')
        total, single, two, four, copies = map(int, found[0])
        extra = re.findall(prefix + r'width three rounds (\d+) of (\d+)', log)
        three = total if r.get('fixed_depth') == 2 else 0
        if extra != ([(str(total), str(total))] if three else []):
            raise ValueError(f'Unexpected width three for {arm} {case}')
        if 'width3' in r:
            gate = re.findall(prefix + r'gate-depth boundary=(\d+) width3=(\d+) observed=(\d+)', log)
            three = r['width3']
            if gate != [(str(r['phase_round']), str(three), str(three))]:
                raise ValueError(f'Invalid gate counters for {arm} {case}')
        if total != r['rounds'] or single + two + three + four != total or copies > four:
            raise ValueError(f'Invalid window counts for {arm} {case}')
        out[case] = dict(rounds=total, single=single, mtp1=two, mtp2=three, mtp3=four-copies,
                         copy3=copies, engine_tps=r['speed'], wall_ms=r['wall'],
                         first_text_ms=r['text'])
    return out


def compare(profile, normal, reverse, by_case=False):
    variant, reference = load(profile, 'widelimit')
    if variant['variant'] != 'matchedfork':
        raise ValueError('Expected matchedFork for token boundaries')
    refs = {r['case']: r for r in reference}
    kind, forward = load(normal, 'widelimit')
    other, backward = load(reverse, 'widelimitrev')
    if (any(kind.get(k) != other.get(k) for k in ('variant', 'sha256', 'reference_sha256'))
            or kind['variant'] == variant['variant'] or not kind['sha256']
            or any(m.get('profile_windows') or m.get('profile_routes') for m in (kind, other))):
        raise ValueError('Expected two orders of the same uninstrumented comparison')
    for r in reference + forward + backward:
        ref = refs[r['case']]
        if r['signature'] != ref['signature'] or r['tokens'] != ref['tokens']:
            raise ValueError(f"Different input or output for {r['case']}")
        if r['case'] == 'warm':
            continue
        first = ref['boundary']['token']
        if (r['finish'] != 'stop' or not 1 <= first < r['tokens']
                or not 0 < r['text'] < r['wall']):
            raise ValueError('Invalid visible boundary or unfinished answer')
        if 'boundary' in r and r['boundary']['token'] != first:
            raise ValueError('Inconsistent token boundary')
    rows = [r for r in forward + backward if r['case'] != 'warm']
    for budget in ('16-', 'full-'):
        if len({r['experts'] for r in rows if r['arm'].startswith(budget)}) != 1:
            raise ValueError('Different expert cache capacities')
    for r in rows:
        if r['cached'] != refs[r['case']]['cached']:
            raise ValueError(f"Different cached prefix length for {r['case']}")
        if ('fetch' in r or 'boundary' in r or r['peak'] > r['limit']
                or r['limit'] != (16384 if r['arm'].startswith('16-') else 31300)):
            raise ValueError('Unexpected profiling or VRAM budget')
    result = {}
    for arm in ARMS:
        group = [r for r in rows if r['arm'] == arm]
        # Counts after first visible emission exclude the final EOS. Control
        # tokens and UTF-8 buffering can make this differ from retokenized text.
        tail = sum(r['tokens'] - refs[r['case']]['boundary']['token'] - 1 for r in group)
        elapsed = sum(r['wall'] for r in group)
        result[arm] = dict(
            answers=len(group), total_ms=elapsed,
            first_text_ms=mean(r['text'] for r in group),
            chars_per_s=1000 * sum(r['chars'] for r in group) / elapsed,
            post_first_non_eos_tps=1000 * tail / sum(r['wall'] - r['text'] for r in group),
            peak_mib=max(r['peak'] for r in group))
        if by_case:
            orders = [window_counts(root, arm, [r for r in batch if r['arm'] == arm and r['case'] != 'warm'])
                      for root, batch in ((normal, forward), (reverse, backward))]
            result[arm]['by_case'] = {case: [order[case] for order in orders]
                                      for case in sorted(CASES - {'warm'})}
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('profile', 'normal', 'reverse'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--by-case', action='store_true',
                        help='include per-request windows and timings in normal, reverse order')
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
