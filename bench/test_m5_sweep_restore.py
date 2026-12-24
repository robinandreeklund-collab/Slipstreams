"""Small CPU oracles for the swept restoration candidate."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from m5_stream_sweep_restore import block_scores, narrow_mask, payload, RESTORE


class RestoreTests(unittest.TestCase):
    def test_loss(self):
        rng = np.random.default_rng(103)
        x = rng.normal(size=(11,3,32))
        gram = x.transpose(1,2,0)@x.transpose(1,0,2)/len(x)
        residual = rng.normal(size=(12,32))
        gain = np.arange(4,dtype=float)
        expected = np.array([np.mean((x[:,i%3]@r)**2) for i,r in enumerate(residual)])
        np.testing.assert_allclose(block_scores(residual,gram),expected)
        np.testing.assert_allclose(block_scores(residual,gram,gain),
                                   expected*np.repeat(.25*gain.mean()+.75*gain,3))
        with self.assertRaises(ValueError):
            block_scores(residual,gram,-gain)

    def test_budget(self):
        n = 196608
        mask = narrow_mask(np.ones(n))
        self.assertEqual(int((~mask).sum()),RESTORE)
        self.assertTrue(mask[RESTORE:].all())
        self.assertEqual(86111759+24*RESTORE*7//2,87100943)
        self.assertLess(87100943,.85*32*3203072)
        for size in (-2,1,n):
            with self.assertRaises(ValueError):
                narrow_mask(np.ones(n),size)

    def test_tiny_msp1(self):
        from unittest.mock import patch
        import zlib
        import m5_stream_pilot as codec
        from m5_stream_sweep_restore import restore
        rng = np.random.default_rng(42)
        raw = rng.integers(256,size=(32,16),dtype=np.uint8)
        scales = zlib.compress(bytes([127])*32)
        with patch.object(codec,"N",1024),patch.object(codec,"SHAPES",((8,64),(8,64))):
            original = codec.decode(codec.record(67,9,0,scales,raw.tobytes()),67,9)
            books = rng.normal(size=(16,8)).astype("<f2").tobytes()
            data = bytes([255])*4+books+rng.bytes(16+32*12)
            blob = codec.record(67,9,3,scales,data)
            grams = [np.stack([np.eye(32)]*2)]*2
            unchanged,_ = restore(blob,raw,original,grams,np.ones(8),9,count=0)
            self.assertEqual(blob,unchanged)
            restored,k = restore(blob,raw,original,grams,np.ones(8),9,count=4)
            self.assertEqual(len(restored),len(blob)+14)
            self.assertTrue(0<=k<=4)
            with self.assertRaises(ValueError):
                restore(restored,raw,original,grams,np.ones(8),9,count=4)

    def test_repack(self):
        mask = narrow_mask(np.array([2,4,0,1,6,9,8,7.]),2)
        raw = np.arange(128,dtype=np.uint8).reshape(8,16)
        triples = np.arange(96,dtype=np.uint8).reshape(8,12)
        ids = np.arange(8,dtype=np.uint8)
        books = bytes(range(256))
        blob = payload(raw,books,ids,triples,mask)
        expected = (bytes([249])+raw[5:7].tobytes()+books+bytes([16,50,116])+
                    triples[:5].tobytes()+triples[7:].tobytes())
        self.assertEqual(blob,expected)
        with self.assertRaises(ValueError):
            payload(raw,books,ids,triples,ids)


if __name__=="__main__":
    unittest.main()
