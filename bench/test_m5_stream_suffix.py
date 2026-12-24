"""Small analytic controls for the suffix probability measurements."""
from pathlib import Path
import math
import sys
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from m5_stream_suffix import metrics


class SuffixTests(unittest.TestCase):
    def test_mask_and_direction(self):
        p = torch.tensor([[.8, .2], [.1, .9]], dtype=torch.float64).log()
        q = torch.tensor([[.4, .6], [.1, .9]], dtype=torch.float64).log()
        r = metrics(p, q, torch.tensor([1, -1]), torch.tensor([True, False]))
        self.assertAlmostEqual(r["kl"], .8*math.log(2)+.2*math.log(1/3))
        self.assertAlmostEqual(r["nll_a"], -math.log(.2))
        self.assertAlmostEqual(r["nll_b"], -math.log(.6))
        self.assertEqual((r["changes"], r["n"]), (1, 1))

    def test_control(self):
        a = torch.tensor([[1000., -1000.], [1., 1.]])
        r = metrics(a, a, None, torch.tensor([True, True]))
        self.assertEqual(r, dict(n=2, kl=0., max_kl=0., changes=0))


if __name__ == "__main__":
    unittest.main()
