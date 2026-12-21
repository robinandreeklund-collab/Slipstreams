"""Measure overlap of expert fetch with other traced CUDA kernels, in microseconds."""
import sqlite3
import sys
from pathlib import Path


def overlap(rows):
    events = []
    for name, start, end in rows:
        lane = int(name != 'k_fetchl')
        events.extend([(start, lane, 1), (end, lane, -1)])
    events.sort()
    active = [0, 0]
    elapsed = [0] * 4
    prev = events[0][0]
    for now, lane, delta in events:
        elapsed[int(active[0] > 0) + 2 * int(active[1] > 0)] += now - prev
        active[lane] += delta
        prev = now
    return dict(zip(('gap', 'fetch_only', 'other_only', 'overlap'), elapsed))


if __name__ == '__main__':
    for arg in sys.argv[1:]:
        path = Path(arg).resolve()
        with sqlite3.connect(path.as_uri()+'?mode=ro', uri=True) as db:
            rows = db.execute('SELECT s.value, k.start, k.end FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.shortName')
            result = overlap(rows)
        print(path.name, {key: round(ns / 1000, 1) for key, ns in result.items()},
              'fetch only %.1f%%' % (100 * result['fetch_only'] / sum(result.values())))
