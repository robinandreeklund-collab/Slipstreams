"""Cross-check batched expert eviction against exhaustive cache-state search."""
from itertools import combinations, product
import unittest

from m5_decode_replay import offline_minimum, simulate


def exhaustive(initial, batches):
    states = {frozenset(e for e in initial if e >= 0): 0}
    for batch in batches:
        updated = {}
        for cache, cost in states.items():
            load_cost = cost + len(batch - cache)
            remaining = cache - batch
            keep = min(len(remaining), len(initial) - len(batch))
            for retained in combinations(remaining, keep):
                after = batch.union(retained)
                updated[after] = min(updated.get(after, load_cost), load_cost)
        states = updated
    return min(states.values())


class CacheBounds(unittest.TestCase):
    def test_pinned_batches(self):
        for initial in ([-1, -1], [1, -1], [0, 3], [0, 1, 3]):
            choices = [frozenset(group) for n in (1, 2) for group in combinations(range(4), n)]
            for batches in product(choices, repeat=3):
                trace = [e for batch in batches for e in (*batch, min(batch), -1)]
                self.assertEqual(offline_minimum(initial, trace), exhaustive(initial, batches))

    def test_protect_hits(self):
        # Expert 0 hits twice, but only once per batch. Expert 1 enters
        # on a miss. LRU would evict 0 when loading 2.
        start = (0, [-1, -1], [0, 0], [])
        trace = [0,-1, 0,0,-1, 0,-1, 1,-1, 2,-1, 0,-1, 3,-1, 4,-1, 0,-1]
        end = (9, [0, 4], [9, 8], trace)
        expected = [dict(card_choices=10, card_fetches=7)] + [dict(card_choices=0, card_fetches=0)] * 28
        for policy in ('slot', 'history'):
            self.assertEqual(simulate(start, end, expected, policy=policy)['loads'], 5)
        self.assertEqual(simulate(start, end, expected)['loads'], 7)
        with self.assertRaises(ValueError):
            simulate(start, end, expected, policy='slot', bonus=348)
        with self.assertRaisesRegex(ValueError, 'Replay differs'):
            simulate(start, end, expected, policy='slot', gpu_policy='slot')

    def test_invalid_batches(self):
        for trace in ([1, 2, 3, -1], [0, 1]):
            with self.assertRaises(ValueError):
                offline_minimum([0, 1], trace)


if __name__ == '__main__':
    unittest.main()
