"""Compare independently addressed MSP1 blocks with the dense CPU decoder."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import zlib

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import m5_stream_pilot as codec
from m5_stream_rank import MixedView
from m5_stream_sweep_restore import payload


class ViewTests(unittest.TestCase):
    def test_exact(self):
        rng = np.random.default_rng(426)
        n = 128
        raw = np.tile(np.arange(16,dtype=np.uint8)*17,(n,1))
        books = rng.normal(size=(16,8)).astype("<f2")
        books[1,2] = -0.
        selectors = np.arange(n,dtype=np.uint8)%16
        triples = rng.integers(256,size=(n,12),dtype=np.uint8)
        scales = rng.integers(100,145,size=n,dtype=np.uint8).tobytes()
        for wide in (0,2,32,62,126,128):
            mask = np.ones(n,bool)
            mask[rng.choice(n,wide,replace=False)] = False
            body = payload(raw,books.tobytes(),selectors,triples,mask)
            view = MixedView(body,scales,wide)
            blob = codec.record(67,5,3,zlib.compress(scales),body)
            with patch.object(codec,"N",32*n),patch.object(codec,"SHAPES",((32,64),(64,32))):
                oracle = np.concatenate([a.numpy().reshape(-1,32) for a in codec.decode(blob,67,5)])
            for group in rng.permutation(n):
                actual = view.block(int(group))
                np.testing.assert_array_equal(actual.view(np.uint32),oracle[group].view(np.uint32))

    def test_reject(self):
        scales = bytes([127])*32
        body = bytes([255])*4+bytes(256+16+384)
        for bad in (body[:-1],body+b"x",body[:4]+b"\x00\x7c"+body[6:]):
            with self.assertRaises(ValueError):
                MixedView(bad,scales,0)
        view = MixedView(body,scales,0)
        for g in (-1,32):
            with self.assertRaises(IndexError):
                view.block(g)


if __name__=="__main__":
    unittest.main()
