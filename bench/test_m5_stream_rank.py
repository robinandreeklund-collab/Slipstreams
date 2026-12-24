"""Check mixed MSP1 stream indexing without loading any weights or GPU."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from m5_stream_rank import locate, rank_index
from m5_stream_sweep_restore import payload, RESTORE


class RankTests(unittest.TestCase):
    def test_entire_geometry(self):
        n = 196608
        rng = np.random.default_rng(954)
        narrow = np.ones(n,bool)
        narrow[rng.choice(n,RESTORE,replace=False)] = False
        flags,bases = rank_index(np.packbits(narrow).tobytes(),n,RESTORE)
        self.assertEqual((flags.nbytes,bases.nbytes),(24576,12288))
        wide_count = narrow_count = 0
        for g,is_narrow in enumerate(narrow):
            expected = (3,narrow_count) if is_narrow else (4,wide_count)
            self.assertEqual(locate(g,flags,bases),expected)
            narrow_count += int(is_narrow)
            wide_count += int(not is_narrow)

    def test_payload_alignment(self):
        rng = np.random.default_rng(673)
        n = 128
        packed = rng.integers(256,size=(n,16),dtype=np.uint8)
        triples = rng.integers(256,size=(n,12),dtype=np.uint8)
        ids = rng.integers(16,size=n,dtype=np.uint8)
        for mask in (np.ones(n,bool),np.zeros(n,bool),np.arange(n)%2==0,
                     ~np.isin(np.arange(n),[0,31,32,63,64,127])):
            body = payload(packed,bytes(256),ids,triples,mask)
            wide = int((~mask).sum())
            flags,bases = rank_index(body[:n//8],n,wide)
            selectors = n//8+16*wide+256
            start = selectors+(n-wide)//2
            for g in range(n):
                width,i = locate(g,flags,bases)
                if width==4:
                    off = n//8+16*i
                    self.assertEqual(body[off:off+16],packed[g].tobytes())
                else:
                    sel = (body[selectors+i//2]>>(4*(i%2)))&15
                    self.assertEqual(sel,ids[g])
                    off = start+12*i
                    self.assertEqual(body[off:off+12],triples[g].tobytes())

    def test_reject(self):
        for args in ((b"",32,0),(bytes(4),32,30),(bytes(4),32,1),
                     (bytes(4),32,34),(bytes(8192),65536,65536)):
            with self.assertRaises(ValueError):
                rank_index(*args)
        for i in (-1,32):
            with self.assertRaises(IndexError):
                locate(i,*rank_index(bytes(4),32,32))


if __name__=="__main__":
    unittest.main()
