"""Verify matrix selection against direct calibration projections."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from m5_stream_moments import choose,moments,ref


class MomentTests(unittest.TestCase):
    def test_direct(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(27,96)).astype(np.float32)
        x[:,1] = x[:,0]
        codes = rng.integers(0,16,size=(12,32),dtype=np.uint8)
        books = rng.normal(size=(16,8)).astype(np.float16)
        ids,q = choose(codes,books,moments(x))
        for i,block in enumerate(codes):
            cols = x[:,i%3*32:i%3*32+32]
            v = ref.E2M1[block]
            idx = np.abs(books[:,:,None]-v).argmin(1)
            err = v-books[np.arange(16)[:,None],idx]
            direct = .5*((err@cols.T)**2).mean(1)
            prior = .25*((err**2)*((cols**2).mean(0)+(x**2).mean())).sum(1)
            k = (direct+prior).argmin()
            self.assertEqual(ids[i],k)
            np.testing.assert_array_equal(q[i],idx[k])

    def test_bad_inputs(self):
        for x in (np.empty((0,32)),np.ones((2,33)),np.full((2,32),np.nan)):
            with self.assertRaises(ValueError):
                moments(x)


if __name__=="__main__":
    unittest.main()
