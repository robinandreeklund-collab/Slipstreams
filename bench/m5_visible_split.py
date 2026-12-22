"""Split verified matchedFork chat runs at the first visible token."""
import json
import sys
from pathlib import Path


def summarize(root):
    rows = json.loads((root / 'verified.json').read_text(encoding='utf8'))
    if not rows:
        raise ValueError('Empty run')
    signatures = {}
    seen = set()
    for arm in ('full-a', 'full-b', '16-a', '16-b'):
        requests = [json.loads(line) for line in
                    (root / f'{arm}.jsonl').read_text(encoding='utf8').splitlines()]
        by_case = {r['case']: r for r in requests}
        verified = [r for r in rows if r['arm'] == arm]
        if len(verified) != len(requests) or len(by_case) != len(requests):
            raise ValueError(f'Incomplete arm {arm}')
        for r in verified:
            case = r['case']
            raw = by_case[case]
            key = (arm, case)
            u = raw['usage']
            if (key in seen or signatures.setdefault(case, r['signature']) != r['signature']
                    or r['signature'][0] != raw['request_sha'] or r['tokens'] != u['completion_tokens']
                    or [c['hash'] for c in raw['channels'].values()] != r['signature'][-1]):
                raise ValueError(f'Mismatched outputs {key}')
            seen.add(key)
            if case == 'warm':
                continue
            mid = r['boundary']
            # Emitted token counts include control tokens. Report actual text separately.
            before = r['visible_engine_ms'] - r['first_engine_ms']
            after = u['decode_ms'] - before
            if (min(before, after, r['wall'] - r['text']) <= 0 or r['text'] != raw['first_visible']
                    or r['wall'] != raw['wall'] or r['tokens'] < mid['token']):
                raise ValueError(f'Invalid durations {key}')
            data = dict(arm=arm, case=case, peak=r['peak'], first_visible_ms=r['text'],
                        tps=u['tokens_per_second'], post_ms=after,
                        post_tps=1000 * (r['tokens'] - mid['token']) / after,
                        e2e_chars_s=1000 * raw['channels']['text']['chars'] / r['wall'],
                        post_gb=(r['fetch_bytes'] - mid['fetch_bytes']) / 1e9,
                        post_rounds=r['rounds'] - mid['rounds'])
            if 'decode_bonus' in r:
                data['decode_bonus'] = r['decode_bonus']
            if 'decode_bonus' in r or arm.endswith('-b'):
                first = r['visible_fork']['exposed_ns'] / 1e6
                rest = r['fork']['exposed_ns'] / 1e6 - first
                data.update(before_pct=100 * first / before, post_pct=100 * rest / after,
                            post_exposed_ms=rest)
                if 'shared_ns' in r['fork']:
                    delta = {k: v - r['visible_fork'][k] for k, v in r['fork'].items()}
                    if (min(delta.values()) < 0 or delta['routed_last'] > delta['layers']
                            or delta['overlap_ns'] > delta['fetch_ns']
                            or delta['tail_ns'] + delta['overlap_ns'] > delta['shared_ns']):
                        raise ValueError(f'Invalid shared expert timing {key}')
                    for field in ('shared', 'overlap', 'tail', 'late', 'fetch'):
                        data[f'post_{field}_ms'] = delta[field + '_ns'] / 1e6
                    data.update(post_layers=delta['layers'], post_routed_last=delta['routed_last'])
            yield data
    if len(seen) != 4 * len(signatures) or len(seen) != len(rows):
        raise ValueError('Missing cases or unexpected arms')


if __name__ == '__main__':
    print(json.dumps(list(summarize(Path(sys.argv[1]))), indent=2))
