"""Compare expert cache policies on verified local matchedOne384 route traces."""
import json
import sys
from pathlib import Path

from m5_decode_replay import read, simulate


def compare(root):
    meta = json.loads((root / 'manifest.json').read_text(encoding='utf8'))
    if not meta.get('profile_routes') or not meta['variant'].startswith('matchedone384'):
        raise ValueError('Expected a matchedOne384 trace run')
    if meta.get('slot_bonus', 0) not in (0, 116):
        raise ValueError('Unknown GPU slot policy')
    if meta.get('history_low', 0) not in (0, 232) or (meta.get('history_low') and meta.get('slot_bonus')):
        raise ValueError('Unknown or conflicting history policy')
    results = json.loads((root / 'verified.json').read_text(encoding='utf8'))
    for arm in ('16-a', '16-b', 'full-a', 'full-b'):
        gpu_policy = 'slot' if meta.get('slot_bonus') else None
        if meta.get('history_low') and arm.startswith('16-'):
            gpu_policy = 'history232'
        cases = [r for r in results if r['arm'] == arm]
        names = {'warm', 'conv', 'prose', 'struct', '16k', '32k', '32k-alt'}
        if len(cases) != len(names) or {r['case'] for r in cases} != names:
            raise ValueError(f'Incomplete cases for {arm}')
        for index, row in enumerate(cases, 1):
            start, end = [read(root / f'{arm}.{index}.{ext}') for ext in ('start', 'end')]
            if len(start[1]) != row['experts']:
                raise ValueError(f'Capacity mismatch for {arm}')
            args = start, end, row['layers']
            # The simulation matching the GPU must reproduce owners, timestamps and layer counts.
            baseline = simulate(*args, gpu_policy=gpu_policy)['loads']
            slot = simulate(*args, policy='slot', gpu_policy=gpu_policy)['loads']
            yield dict(arm=arm, case=row['case'], lru=baseline,
                       single_hit=simulate(*args, bonus=348)['loads'],
                       slot=slot,
                       history=simulate(*args, policy='history')['loads'],
                       history232=simulate(*args, policy='history232')['loads'])


if __name__ == '__main__':
    print(json.dumps(list(compare(Path(sys.argv[1]))), indent=2))
