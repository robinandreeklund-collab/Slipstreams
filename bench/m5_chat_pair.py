"""Join verified, uninstrumented Swedish chat pairs to matching token boundaries."""
import argparse
import json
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


def compare(profile, normal, reverse):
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
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('profile', 'normal', 'reverse'):
        parser.add_argument(name, type=Path)
    print(json.dumps(compare(**vars(parser.parse_args())), indent=2))
