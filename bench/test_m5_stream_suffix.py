"""Small analytic controls for the suffix probability measurements."""
from pathlib import Path
import math
import sys
import unittest
from unittest.mock import patch, Mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import m5_stream_suffix as replay
from m5_stream_suffix import metrics, label_diagnostics, route_diagnostics


class SuffixTests(unittest.TestCase):
    def test_mask_and_direction(self):
        p = torch.tensor([[.8, .2], [.1, .9]], dtype=torch.float64).log()
        q = torch.tensor([[.4, .6], [.1, .9]], dtype=torch.float64).log()
        r = metrics(p, q, torch.tensor([1, -1]), torch.tensor([True, False]))
        self.assertAlmostEqual(r["kl"], .8*math.log(2)+.2*math.log(1/3))
        self.assertAlmostEqual(r["nll_a"], -math.log(.2))
        self.assertAlmostEqual(r["nll_b"], -math.log(.6))
        self.assertEqual((r["changes"], r["n"]), (1, 1))

    def test_repeated_prefix_and_generated_exclusion(self):
        a = torch.zeros(7, 3)
        b = a.clone()
        b[[0,4], 1] = -1
        b[3, 0] = 100
        d = label_diagnostics(a,b,torch.tensor([1,2,-1,-1,1,0,-1]),
                              [1,1,1,1,2,2,2], [[0,1,2],[0,1,0]])
        self.assertEqual(d["repeated"]["n"],2)
        self.assertEqual(d["unique"]["n"],2)
        self.assertEqual(d["deduplicated"]["n"],3)
        self.assertAlmostEqual(d["deduplicated"]["delta_nll"],d["all"]["delta_nll"]*2/3)
        self.assertEqual(d["body"], d["all"])

    def test_predictor_alignment(self):
        a = torch.zeros(4,2)
        b = a.clone()
        b[0,0], b[2,0], b[3,0] = -2, 1, -30
        r = route_diagnostics(a,b,torch.tensor([0,1,0,-1]),
                              torch.tensor([True,False,False,True]))
        self.assertEqual((r["peak_position"],r["peak_exposed"]),(0,True))
        self.assertEqual((r["exposed"]["n"],r["unexposed"]["n"]),(1,2))
        self.assertGreater(r["exposed"]["net"],0)
        self.assertLess(r["unexposed"]["net"],0)

    def test_restore_dispatch(self):
        # Expert 1 stays original, 2 gets restored, 3 is outside the sample.
        model = Mock()
        model.s.expert.return_value = 100
        plan = {"policies":{"sensitivity":{"keep":[1]}}}
        repair = {"records":{"2":{}}}
        formats = ("original","adaptive-all","sensitivity","restore-weighted")
        data = [(None,torch.tensor([[1,2,3]]),torch.ones(1,1),torch.ones(1,3))]
        def variants(model,e,*args):
            yield "original", e
            yield "adaptive-all", e*10
            if e == 2:
                yield "restore-weighted", 30
        with patch.object(replay,"candidates",variants), patch.object(
                replay.codec,"forward",lambda model,x,w:x*w):
            totals = replay.aggregate(model,data,{1,2},None,{},formats,plan,repair)
        self.assertEqual([totals[k][0].item() for k in formats],[103,130,121,131])

    def test_mixed_cache(self):
        import numpy as np
        model = Mock()
        model.s.expert.return_value = "original"
        model.s.raw.return_value = (np.zeros(16,dtype=np.uint8),)
        row = {"sha256":"0"*64}
        manifest = dict(payload={"mixed":100},records={"2":{"mixed":row}},improved_both=True)
        for bad in (dict(manifest,improved_both=False),dict(manifest,payload={"mixed":1,"sweep":2})):
            with self.assertRaises(ValueError):
                replay.repair_mode(bad)
        with patch("m5_stream_records.read",return_value=b"record") as read, patch.object(
                replay.codec,"decode",return_value="decoded") as decode, patch.object(
                replay.codec,"encode",return_value=[]):
            variants = list(replay.candidates(model,2,None,{},None,manifest))
            self.assertEqual(variants,[("original","original"),("mixed","decoded")])
            read.assert_called_once_with(row)
            decode.assert_called_once_with(b"record",67,2)

    def test_control(self):
        a = torch.tensor([[1000., -1000.], [1., 1.]])
        r = metrics(a, a, None, torch.tensor([True, True]))
        self.assertEqual(r, dict(n=2, kl=0., max_kl=0., changes=0))


if __name__ == "__main__":
    unittest.main()
