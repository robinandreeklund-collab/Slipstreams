"""Generate independent cold and repeated-visit kernels with engine projections."""
from pathlib import Path
import build_m5_stream_w2tile

s=Path(".stream-lab/w2tile.cu").read_text(encoding="utf-8")
s=s[:s.index('extern "C"')]
s=s.replace("void k_exp1(const uint8_t *base,", "void k_exp1(const int *slot,const uint8_t *base,")
s=s.replace("void k_exp2(const uint8_t *base,", "void k_exp2(const int *slot,const uint8_t *base,")
s=s.replace("base+blockIdx.y*3342336","base+(slot ? slot[blockIdx.y] : int(blockIdx.y))*3342336")
s=s.replace("void restore(const unsigned char", "void restore(const int *slot,const unsigned char")
s=s.replace("src+=e*3342336;", "src+=slot[e]*3342336;")
Path(".stream-lab/w2cache.cu").write_text(s+Path("bench/m5_stream_w2cache.cu").read_text(),encoding="utf-8")
