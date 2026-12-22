"""Replay local M5_TRACE_DECODE traces. Never publish raw route files."""
from array import array
import heapq
import json
from math import log2
from pathlib import Path
import sys


# Mirror the integer log-frequency update in m5.cu. Zero is an unseen expert.
HISTORY_ADD = tuple(round(32 * log2(1 + 2**(-i/32))) for i in range(256))


def history512(old, age):
    if not old:
        return 1
    d = old - 1 - (age + 8) // 16
    return 1 + min(254, max(0, d) + HISTORY_ADD[min(255, abs(d))])


def read(path):
    data = array('i')
    data.frombytes(path.read_bytes())
    n, clock = data[:2]
    if n <= 512 or len(data) < 2+2*n:
        raise ValueError('Bad cache snapshot')
    return clock, list(data[2:2+n]), list(data[2+n:2+2*n]), data[2+2*n:]


def simulate(start, end, expected, bonus=0, gpu_bonus=0, policy=None, gpu_policy=None):
    # Mark all hits before selecting victims. CUDA sorts simultaneous misses
    # by expert ID and breaks ties between timestamps by physical slot.
    clock, initial, stamps, empty = start
    if policy not in (None, 'slot', 'history', 'history232', 'history512') or (policy and bonus):
        raise ValueError('Choose a single eviction policy')
    owner, used = initial.copy(), stamps.copy()
    if policy == 'slot':
        hits = [0] * len(initial)
    elif policy in ('history', 'history232', 'history512'):
        decay = 232 if policy == 'history232' else 174
        last = [-10**9] * (29 * 512)
        count = [0] * len(last)
        for expert, timestamp in zip(initial, stamps):
            if expert >= 0:
                last[expert], count[expert] = timestamp, 1
    pos = {e:i for i,e in enumerate(owner) if e >= 0}
    queue = [(v,i,i) for i,v in enumerate(used)]
    heapq.heapify(queue)
    version = list(range(len(owner)))
    serial = len(owner)
    evicted = {}
    again = [0,0,0]
    loads = [0]*29
    choices = [0]*29
    batch = set()
    for e in end[3]:
        if e != -1:
            if not 0 <= e < 29*512:
                raise ValueError('Expert outside model')
            choices[e//512] += 1
            batch.add(e)
            continue
        clock += 1
        pending = []
        misses = []
        for e in batch:
            if e not in pos:
                misses.append(e)
            else:
                i = pos[e]
                version[i] = -1
                if policy == 'slot':
                    hits[i] = min(4, hits[i] + 1)
                pending.append((i,bonus))
        for e in sorted(misses):
            loads[e//512] += 1
            if e in evicted:
                delta = clock - evicted[e]
                for j,limit in enumerate((29,58,116)):
                    again[j] += delta <= limit
            while True:
                _,i,v = heapq.heappop(queue)
                if version[i] == v:
                    break
            if owner[i] >= 0:
                evicted[owner[i]] = clock
                del pos[owner[i]]
            owner[i] = e
            pos[e] = i
            if policy == 'slot':
                hits[i] = 0
            pending.append((i,0))
        for i,extra in pending:
            # The cache clock ticks once per placement, including the draft layer.
            # Score a distinct expert once per batch, even for repeated rows.
            if policy == 'slot':
                extra = 116 * hits[i]
            elif policy in ('history', 'history232', 'history512'):
                expert = owner[i]
                age = clock - last[expert]
                last[expert] = clock
                if policy == 'history512':
                    count[expert] = history512(count[expert], age)
                    extra = 8 * (count[expert] - 1)
                else:
                    count[expert] = min(6, max(0, count[expert] - age // decay) + 1)
                    extra = 116 * min(4, count[expert] - 1)
            used[i] = clock
            version[i] = serial
            heapq.heappush(queue,(clock+extra,i,serial))
            serial += 1
        batch.clear()
    if batch or empty or clock != end[0] or choices != [x['card_choices'] for x in expected]:
        raise ValueError('Incomplete route trace')
    if policy == gpu_policy and bonus == gpu_bonus and (owner != end[1] or used != end[2] or loads != [x['card_fetches'] for x in expected]):
        raise ValueError('Replay differs from GPU placement')
    result = dict(bonus=bonus, loads=sum(loads), reloads_within_29_58_116=again)
    if policy:
        result['policy'] = policy
    return result

def offline_minimum(initial, trace):
    """Farthest-next-use eviction with all experts of a batch pinned together."""
    batches, current = [], set()
    for e in trace:
        if e == -1:
            if len(current) > len(initial):
                raise ValueError('Batch exceeds expert capacity')
            batches.append(current)
            current = set()
        else:
            current.add(e)
    if current:
        raise ValueError('Incomplete route batch')

    never = len(batches)
    future = {}
    next_use = [None] * never
    for t in reversed(range(never)):
        next_use[t] = {e: future.get(e, never) for e in batches[t]}
        for e in batches[t]:
            future[e] = t

    resident = {e: future.get(e, never) for e in initial if e >= 0}
    queue = [(-t, e) for e, t in resident.items()]
    heapq.heapify(queue)
    loads = 0
    for t, batch in enumerate(batches):
        missing = batch.difference(resident)
        loads += len(missing)
        # Existing hits have next use t, so every eligible victim ranks
        # ahead of them. Insert the newly loaded experts only after eviction.
        for _ in range(max(0, len(resident) + len(missing) - len(initial))):
            while True:
                negative, e = heapq.heappop(queue)
                if resident.get(e) == -negative:
                    break
            if e in batch:
                raise ValueError('Eviction would invalidate a current hit')
            del resident[e]
        for e, when in next_use[t].items():
            resident[e] = when
            heapq.heappush(queue, (-when, e))
        if len(queue) > 3 * len(initial):
            queue = [(-when, e) for e, when in resident.items()]
            heapq.heapify(queue)
    return loads


def replay(root, gpu_bonus=0):
    rows = json.loads((root/'verified.json').read_text('utf8'))
    results = []
    for arm in ('16-b','full-b'):
        trace = sorted(root.glob(arm+'.*.end'),key=lambda p:int(p.stem.split('.')[-1]))
        cases = [r for r in rows if r['arm']==arm]
        if len(cases)!=3 or len(trace)!=len(cases):
            raise ValueError(f'Expected three decode traces for {arm}')
        for p,row in zip(trace,cases):
            start,end = read(p.with_suffix('.start')),read(p)
            if len(start[1]) != row['experts']:
                raise ValueError('Capacity mismatch')
            policies = [simulate(start,end,row['layers'],b,gpu_bonus) for b in ((0,348) if gpu_bonus else (0,29,58,116,174,232,348,464,696))]
            print(arm,row['case'],[x['loads'] for x in policies],policies[0]['reloads_within_29_58_116'],flush=True)
            minimum = offline_minimum(start[1], end[3])
            if minimum > min(x['loads'] for x in policies):
                raise ValueError('Invalid offline minimum')
            results.append(dict(arm=arm,case=row['case'],policies=policies,offline_minimum=minimum))
    (root/'replay.json').write_text(json.dumps(results,indent=2)+'\n',encoding='utf8')


if __name__ == '__main__':
    root = Path(sys.argv[1])
    replay(root,348 if json.loads((root/'manifest.json').read_text())['mode']=='tailbonuscheck' else 0)
