"""Weighted exact W2 replay, one warp per two-channel slab on mapped host memory."""
from pathlib import Path
import build_m5_stream_w2sum
from m5_stream_splitgrid27 import replace_once

s=Path(".stream-lab/w2sum.cu").read_text(encoding="utf-8")
a=s.index('extern "C"')
s=s[:a]+r"""
__global__ void scatter_pair27(const unsigned char *src,unsigned char *dst,
    const int *id,const int *slot,const float2 *h,unsigned *valid,int *counts){
    const int e=blockIdx.y,s=slot[e],g=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    int need=0;
    if(!lane) {
        const float2 v=h[e*2048+g];
        const unsigned bit=1u<<(g%32);
        need=(v.x!=0 || v.y!=0) && !(atomicOr(valid+s*64+g/32,bit)&bit);
        if(need && counts) atomicAdd(counts+e,1);
    }
    if(!__shfl_sync(0xffffffffu,need,0)) return;
    const unsigned char *p=src+size_t(id[e])*3342336+1769472+g*768;
    unsigned char *q=dst+size_t(s)*3342336+1671168+g;
    #pragma unroll
    for(int k=0;k<6;k++){
        unsigned v=reinterpret_cast<const unsigned*>(p)[k*32+lane];
        #pragma unroll
        for(int j=0;j<4;j++) q[((k*32+lane)*4+j)*2048]=static_cast<unsigned char>(v>>(8*j));
    }
}
"""+s[a:]
s=replace_once(s,"        if(partial){",r"""
        if(partial==2){
            scatter_pair27<<<dim3(512,20),128,0,stream>>>((const unsigned char*)dev,(unsigned char*)dst,
                ids+i,slots+i,h,valid,counts?counts+i:nullptr);
        } else if(partial==1){""")
Path(".stream-lab/w2pair27.cu").write_text(s,encoding="utf-8")
