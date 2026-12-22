"""Reproduce the 22 December matched chat summary offline from committed results."""
import json
import math
import sys
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).parent / 'measurements/m5-2026-12-21/codex-longtail'
PROFILES = {'16': (16384, 1943, 6.49), 'full': (31300, 6612, 22.10)}
CASES = {
    'branchchat': [f'{name}{n}' for n in (32, 81, 158, 270)
                   for name in ('seed', 'extend', 'rewrite', 'clarify', 'follow')],
    'wideturn': [f'{prefix}{i}' for prefix in ('kort', 'lang') for i in range(5)],
}
CASES['widelimit'] = CASES['wideturn']


def check(ok, context):
    if not ok:
        raise ValueError(context)


def verify():
    pairs = {key: [] for key in PROFILES}
    prior = dict(branchchat='wide-branch-chat', wideturn='wide-turn', widelimit='wide-limit')
    binaries = set()
    for mode, names in CASES.items():
        earlier = json.loads((ROOT / f'{prior[mode]}.json').read_bytes())
        signatures = {r['case']: r['signature'] for r in earlier[0]['rows']}
        runs = json.loads((ROOT / f'matched-{mode}.json').read_bytes())
        check([r['manifest']['mode'] for r in runs] == [mode, mode+'rev'], mode)
        for run in runs:
            meta = run['manifest']
            check(meta['variant'] == 'matchedchat', run['run'])
            binaries.add((meta['sha256']['m5.exe'], meta['sha256']['use.bin']))
            rows = run['rows']
            check(len(rows) == 4*(1+len(names)), run['run'])
            for profile, limits in PROFILES.items():
                arms = []
                for letter in 'ab':
                    arm = profile+'-'+letter
                    group = [r for r in rows if r['arm'] == arm]
                    check([r['case'] for r in group] == ['warm']+names, (run['run'], arm))
                    for r in group:
                        name = r['case']
                        key = (mode, name)
                        check((r['limit'], r['experts'], r['cache_gb']) == limits, key)
                        check(0 < r['peak'] <= r['limit'], key)
                        check(signatures[name] == r['signature'], key)
                        check(len(r['signature']) == 6 and r['signature'][1:3] == [r['finish'], r['tokens']], key)
                        if name == 'warm':
                            continue
                        # seed81 shares 424 tokens with the preceding order list.
                        if mode == 'branchchat':
                            hit = not name.startswith('seed') or name == 'seed81'
                        else:
                            hit = not name.endswith('0')
                        check(bool(r['cached']) == (letter == 'b' and hit), key)
                        check(r['finish'] == 'stop' and 0 < r['first'] <= r['text'] <= r['wall'], key)
                    arms.append(group[1:])
                pairs[profile].extend(zip(*arms))
    check(len(binaries) == 1, 'Different binary or expert ranking')
    return pairs


def slot_pairs(roots):
    """Check both release runs against the original Swedish conversation signatures."""
    prior = json.loads((ROOT / 'wide-limit.json').read_bytes())
    signatures = {r['case']: r['signature'] for r in prior[0]['rows']}
    names = ['warm'] + CASES['widelimit']
    pairs = {key: [] for key in PROFILES}
    manifests = set()
    seen = set()
    for root in roots:
        meta = json.loads((root / 'manifest.json').read_bytes())
        mode = meta['mode']
        check(mode in ('widelimit', 'widelimitrev') and mode not in seen, mode)
        seen.add(mode)
        check(meta['variant'] == 'matchedslotchat' and not meta.get('profile_routes')
              and not meta.get('profile_windows'), root)
        check(meta['reference_sha256'] not in meta['sha256'].values(), 'Identical builds')
        manifests.add((meta['gpu'], meta['reference_sha256'], tuple(sorted(meta['sha256'].items()))))
        rows = json.loads((root / 'verified.json').read_bytes())
        check(len(rows) == 4 * len(names), root)
        for profile, (limit, experts, _) in PROFILES.items():
            arms = []
            for letter in 'ab':
                arm = profile + '-' + letter
                group = [r for r in rows if r['arm'] == arm]
                check([r['case'] for r in group] == names, (root, arm))
                for r in group:
                    case = r['case']
                    key = (root, arm, case)
                    check(r['limit'] == limit and 0 < r['peak'] <= limit and r['experts'] == experts, key)
                    check(r['signature'] == signatures[case] and
                          r['signature'][1:3] == [r['finish'], r['tokens']], key)
                    if case != 'warm':
                        check(r['finish'] == 'stop' and 0 < r['first'] <= r['text'] <= r['wall'], key)
                        check(r['chars'] > 0 and bool(r['cached']) == (not case.endswith('0')), key)
                arms.append(group[1:])
            for a, b in zip(*arms):
                check((a['cached'], a['chars']) == (b['cached'], b['chars']), a['case'])
                pairs[profile].append((a, b))
    check(len(seen) == 2 and len(manifests) == 1, 'Expected both orders with identical builds and inputs')
    return pairs


def summarize(pairs):
    for profile, group in pairs.items():
        for subset in ('all', 'hit', 'miss'):
            rows = [(a, b) for a, b in group if subset == 'all' or bool(b['cached']) == (subset == 'hit')]
            print(profile, subset, len(rows), 'pairs')
            for k in ('first', 'text', 'wall', 'speed'):
                a, b = zip(*[(r[k], s[k]) for r, s in rows])
                wins = sum(y > x if k == 'speed' else y < x for x, y in zip(a, b))
                print(k, 'wins', wins, 'mean/median/p95',
                      *[(round(mean(v), 2), round(median(v), 2),
                         round(sorted(v)[math.ceil(.95*len(v))-1], 2)) for v in (a, b)])
            print('peak MiB', *[max(r['peak'] for r in arm) for arm in zip(*rows)])


if __name__ == '__main__':
    if len(sys.argv) == 1:
        summarize(verify())
    else:
        pairs = slot_pairs([Path(x) for x in sys.argv[1:]])
        summarize(pairs)
        for profile, group in pairs.items():
            for subset in ('all', 'JSON', 'short'):
                selected = [(a, b) for a, b in group if subset == 'all' or
                            a['case'].endswith('2') == (subset == 'JSON')]
                for label, arm in zip('ab', zip(*selected)):
                    wall = sum(r['wall'] for r in arm)
                    print(profile, subset, label, 'total ms', round(wall, 1), 'visible chars/s',
                          round(1000 * sum(r['chars'] for r in arm) / wall, 2))
