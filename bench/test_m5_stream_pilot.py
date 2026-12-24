"""Run from the repo root with the Mistral reference Python environment."""
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import m5_stream_pilot as pilot
from m5_stream_allocate import allocate


class PilotTests(unittest.TestCase):
    def test_allocation(self):
        curves = [{0:9,1:7,2:0},{0:5,1:1,2:0}]
        self.assertEqual(allocate(curves,2),(5,(2,0)))
        self.assertEqual(allocate(curves,3),(1,(2,1)))
        with self.assertRaises(ValueError):
            allocate(curves,5)
        with self.assertRaises(ValueError):
            allocate([{0:float("nan")}],0)

    @torch.enable_grad()
    def test_output_gain(self):
        x = torch.tensor([[-2.,0.,1.,3.]],dtype=torch.float64,requires_grad=True)
        w = torch.tensor([[2.,3.,1.,4.],[1.,2.,3.,4.]],dtype=torch.float64)
        y = torch.relu(16*torch.tanh(x/16)).square() @ w.T
        expected = sum(torch.autograd.grad(v,x,retain_graph=True)[0].square() for v in y[0])
        np.testing.assert_allclose(pilot.output_gain(x.detach(),w,16),expected[0].numpy())

    def test_bits(self):
        q = np.tile(np.arange(8, dtype=np.uint8), 4).reshape(1, 32)
        blob = pilot.pack3(q)
        self.assertEqual(len(blob), 12)
        self.assertEqual(blob[:3], bytes.fromhex("88c6fa"))
        np.testing.assert_array_equal(q, pilot.unpack3(blob))

    def test_weighted_loss(self):
        residual = np.ones((pilot.N//32, 32), np.float32)
        scale = np.full(len(residual), 127, np.uint8)
        profile = [np.ones(cols, np.float32) for _, cols in pilot.SHAPES]
        np.testing.assert_array_equal(pilot.weighted_loss(residual, scale, profile), 32)
        profile[0][:32] *= 3
        score = pilot.weighted_loss(residual, scale, profile)
        self.assertGreater(score[0], score[1])
        self.assertEqual(score[0], score[24])
        self.assertEqual(score[len(score)//2], 32)
        profile[0][0] = np.nan
        with self.assertRaises(ValueError):
            pilot.weighted_loss(residual, scale, profile)

    def test_records(self):
        rng = np.random.default_rng(99)
        packed = rng.integers(0, 256, (pilot.N//32, 16), dtype=np.uint8)
        scales = rng.integers(116, 121, len(packed), dtype=np.uint8)
        reference = pilot.ref.E2M1[pilot.nibbles(packed)]
        reference = np.ldexp(reference, scales.astype(np.int32)[:, None] - 127)
        results = dict(pilot.encode(packed, scales, 6, 42))
        uniform = [np.ones(cols, np.float32) for _, cols in pilot.SHAPES]
        weighted = dict(pilot.encode(packed, scales, 6, 42, uniform, repair=True))
        restored = weighted.pop("restore")
        self.assertEqual(restored, weighted.pop("restore-weighted"))
        self.assertEqual(len(restored)-len(results["adaptive-all"]), 41216)
        def blocks(blob):
            return np.concatenate([w.numpy().reshape(-1,32) for w in pilot.decode(blob,6,42)])
        narrow = blocks(results["adaptive-all"])
        order = np.argsort(((reference-narrow)**2).sum(1),kind="stable")
        narrow[order[-11776:]] = reference[order[-11776:]]
        np.testing.assert_array_equal(blocks(restored),narrow)
        self.assertEqual(weighted.pop("activation"), results["adaptive"])
        self.assertEqual(weighted, results)
        for name, blob in results.items():
            w1, w2 = pilot.decode(blob, 6, 42)
            self.assertEqual((tuple(w1.shape), tuple(w2.shape)), pilot.SHAPES)
            got = torch.cat((w1.flatten(), w2.flatten())).numpy().reshape(-1, 32)
            self.assertTrue(np.isfinite(got).all())
            if name == "lossless":
                self.assertEqual(reference.tobytes(), got.tobytes())
            elif name.startswith("adaptive"):
                # Recompute codewords independently of payload unpacking.
                orig = pilot.nibbles(packed)
                books, ids, codes = pilot.adaptive(orig)
                approx = np.ldexp(books[ids[:, None], codes].astype(np.float32),
                                  scales.astype(np.int32)[:, None] - 127)
                if name == "adaptive":
                    loss = ((reference-approx)**2).sum(1)
                    preserve = np.argsort(loss, kind="stable")[len(orig)*3//4:]
                    approx[preserve] = reference[preserve]
                np.testing.assert_array_equal(got, approx)
            with self.assertRaises(ValueError):
                pilot.decode(blob, 6, 41)
            with self.assertRaises(ValueError):
                pilot.decode(blob[:-1] + bytes([blob[-1] ^ 1]), 6, 42)


if __name__ == "__main__":
    unittest.main()
