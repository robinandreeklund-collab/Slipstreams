"""Host-side rank index for random access to mixed MSP1 bodies.

The persistent bitmap uses high-bit first narrow flags. The transient
index uses low-bit first wide flags so a single popcount of the lower
bits yields the number of earlier wide blocks in a 32-block word.
"""
import numpy as np


def rank_index(bitmap, blocks, wide_count):
    if (blocks<=0 or blocks%32 or not 0<=wide_count<=min(65535,blocks)
            or wide_count%2 or len(bitmap)!=blocks//8):
        raise ValueError("invalid mixed geometry")
    wide = 1-np.unpackbits(np.frombuffer(bitmap,np.uint8))
    counts = wide.reshape(-1,32).sum(1,dtype=np.uint32)
    if int(counts.sum())!=wide_count:
        raise ValueError("unexpected number of wide blocks")
    bases = (counts.cumsum(dtype=np.uint32)-counts).astype("<u2")
    flags = np.packbits(wide,bitorder="little").view("<u4")
    return flags,bases


def locate(group,flags,bases):
    """Scalar oracle for a CUDA lane. Return width in bits and stream index."""
    word,bit = divmod(int(group),32)
    if word<0 or word>=len(flags) or len(flags)!=len(bases):
        raise IndexError(group)
    mask = int(flags[word])
    before = int(bases[word])+(mask & ((1<<bit)-1)).bit_count()
    if mask & (1<<bit):
        return 4,before
    return 3,int(group)-before


class MixedView:
    """Read one 32-weight block from MSP1 mode 3, without matrix expansion."""

    def __init__(self,body,scales,wide_count):
        self.body = memoryview(body).cast("B")
        self.scales = memoryview(scales).cast("B")
        n = len(self.scales)
        self.flags,self.bases = rank_index(self.body[:n//8],n,wide_count)
        self.wide = n//8
        self.books = self.wide+16*wide_count
        self.selectors = self.books+256
        self.symbols = self.selectors+(n-wide_count)//2
        if len(self.body)!=self.symbols+12*(n-wide_count):
            raise ValueError("invalid mixed body length")
        self.codebooks = np.frombuffer(self.body,"<f2",128,self.books).reshape(16,8)
        if not np.isfinite(self.codebooks).all():
            raise ValueError("nonfinite codebook")

    def block(self,group):
        width,index = locate(group,self.flags,self.bases)
        if width==4:
            start = self.wide+16*index
            levels = (0.,.5,1.,1.5,2.,3.,4.,6.)
            table = levels+tuple(-v for v in levels)
        else:
            start = self.symbols+12*index
            pair = self.body[self.selectors+index//2]
            table = self.codebooks[(pair>>(4*(index&1)))&15]
        word = int.from_bytes(self.body[start:start+4*width],"little")
        mask = (1<<width)-1
        values = np.asarray([table[(word>>(width*j))&mask] for j in range(32)],np.float32)
        return np.ldexp(values,self.scales[group]-127)
