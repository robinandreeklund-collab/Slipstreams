"""Synthetic router probes with known top-10 boundaries."""
from pathlib import Path
import sys
import unittest

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from m5_stream_next_router import boundary, routing_delta


def scenario(keys):
    return None,torch.argsort(keys,dim=1,descending=True,stable=True)[:,:10],keys,torch.ones_like(keys)


class RouterTests(unittest.TestCase):
    def test_change_and_reorder(self):
        scores = torch.arange(11,0,-1).float().repeat(3,1)
        altered = scores.clone()
        altered[0,10] = 2.5
        altered[1,0] = 9.5
        a,b = scenario(scores),scenario(altered)
        self.assertEqual(routing_delta(a[1],b[1]),dict(set_changes=1,slots_replaced=1,
                                                       top1_changes=1,rank_changes=2))
        r = boundary(a,b,torch.tensor([True,True,False]))
        self.assertAlmostEqual(r["total_variation_sum"],.1)
        self.assertAlmostEqual(r["switch_variation_sum"],.1)
        with self.assertRaises(ValueError):
            boundary(a,b,torch.tensor([False,True,False]))

    def test_strict_gap(self):
        scores = torch.arange(11,0,-1).float().repeat(2,1)
        altered = scores.clone()
        altered[:,10] += torch.tensor([.49,.5])
        r = boundary(scenario(scores),scenario(altered),torch.tensor([True,True]))
        self.assertEqual(r["certified_exposed"],1)
        self.assertEqual(r["total_variation_sum"],0)


if __name__=="__main__":
    unittest.main()
