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
