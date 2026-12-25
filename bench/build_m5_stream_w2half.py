"""Four-channel refill granularity, preserve engine native layout."""
from pathlib import Path
import build_m5_stream_w2scatter
s=Path(".stream-lab/w2scatter.cu").read_text(encoding="utf-8")
a=s.index("__global__ void scatter_words")
b=s.index('extern "C"',a)
body=s[a:b].replace('const unsigned *src,unsigned *dst','const unsigned short *src,unsigned short *dst').replace('p<4','p<2').replace('4*g+p','2*g+p').replace('counts+e,4','counts+e,2').replace('row+=256','row+=128').replace('835584','1671168').replace('417792+row*512','835584+row*1024').replace('442368','884736')
s=s[:a]+body+s[b:].replace('dim3(512,10),256','dim3(1024,10),128').replace('(const unsigned*)dev,(unsigned*)dst','(const unsigned short*)dev,(unsigned short*)dst')
Path(".stream-lab/w2half.cu").write_text(s,encoding="utf-8")
