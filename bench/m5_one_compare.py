"""Compare verified matchedOne384 or matchedPause384 runs, retaining arm order and client timings."""
import json
import sys
from pathlib import Path


def compare(roots):
    references = {}
    seen = set()
    rows = []
    for root in roots:
        meta = json.loads((root / 'manifest.json').read_text(encoding='utf8'))
        order = meta['variant']
        family = order.removesuffix('reverse')
        if (family not in ('matchedone384', 'matchedpause384', 'matchedslot384', 'matchedslot384fixed', 'matchedslot384release', 'matchedslot384history') or order in seen
                or references.setdefault('family', family) != family
                or meta['mode'] != 'vram' or meta['profile_windows'] or meta.get('profile_routes')):
            raise ValueError(f'{root}: expected one timing run per order')
        seen.add(order)
        if family == 'matchedslot384release':
            ref = meta['reference_sha256']
            if references.setdefault('reference', ref) != ref or ref in meta['sha256'].values():
                raise ValueError('Different or invalid reference binary')
        for key in ('gpu', 'sha256'):
            if references.setdefault(key, meta[key]) != meta[key]:
                raise ValueError(f'{root}: different {key}')
        verified = json.loads((root / 'verified.json').read_text(encoding='utf8'))
        expected = {'warm', 'conv', 'prose', 'struct', '32k', '32k-alt', '16k'}
        if len(verified) != 4 * len(expected):
            raise ValueError('Incomplete result')
        for arm in ('full-a', 'full-b', '16-a', '16-b'):
            profile, policy = arm.split('-')
            cases = {v['case']: v for v in verified if v['arm'] == arm}
            if set(cases) != expected:
                raise ValueError(f'{arm}: missing verified cases')
            for line in (root / f'{arm}.jsonl').read_text(encoding='utf8').splitlines():
                raw = json.loads(line)
                case = raw['case']
                v = cases.pop(case)
                sig = v['signature']
                if (references.setdefault(case, sig) != sig or sig[0] != raw['request_sha']
                        or sig[1] != raw['finish'] or sig[2] != raw['usage']['completion_tokens']
                        or sig[-1] != [c['hash'] for c in raw['channels'].values()]
                        or v['wall'] != raw['wall'] or v['speed'] != raw['usage']['tokens_per_second']):
                    raise ValueError(f'{arm}/{case}: input, output or timing mismatch')
                if (references.setdefault(profile, v['experts']) != v['experts']
                        or not 0 < v['peak'] <= (16384 if profile == '16' else 31300)):
                    raise ValueError(f'{arm}: unmatched expert capacity or VRAM overrun')
                if case == 'warm':
                    continue
                text = raw['channels']['text']
                if not text['chars'] or text['first'] != raw['first_visible']:
                    raise ValueError(f'{arm}/{case}: no visible text')
                r = dict(order=order, profile=profile, policy=policy, case=case,
                         engine_tps=v['speed'], first_text_ms=text['first'], wall_ms=v['wall'],
                         chars_per_s=1000 * text['chars'] / v['wall'], peak_mib=v['peak'])
                if family in ('matchedslot384release', 'matchedslot384history'):
                    r.update(rounds=v['rounds'])
                elif family.startswith('matchedslot384'):
                    r.update(fetch_gb=v['fetch']['fetch_bytes']/1e9, rounds=v['rounds'])
                    if family == 'matchedslot384fixed' and references.setdefault(('draft',case), v['draft']) != v['draft']:
                        raise ValueError(f'{arm}/{case}: different draft decisions')
                if family == 'matchedpause384':
                    r.update(pause_limit=64 if policy == 'a' else 16, paused=v['paused'],
                             copied=v['copied'], rounds=v['rounds'])
                if 'engine_ms' in v:
                    t = v['engine_ms']
                    r.update(first64_tps=63000 / (t['64'] - t['1']),
                             last320_tps=320000 / (t['384'] - t['64']),
                             rounds=v['rounds'], fetch_gb=v['fetch']['fetch_bytes'] / 1e9)
                rows.append(r)
            if cases:
                raise ValueError(f'{arm}: missing HTTP results')
    if len(seen) != 2:
        raise ValueError('Both orders are required')
    return rows


if __name__ == '__main__':
    print(json.dumps(compare([Path(name) for name in sys.argv[1:]]), indent=2))
