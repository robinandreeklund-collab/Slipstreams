"""Coalesce validity updates by bitmap word before assigning pairs to warps."""
from pathlib import Path
import build_m5_stream_w2pair27

s=Path(".stream-lab/w2pair27.cu").read_text(encoding="utf-8")
b=s.index('extern "C"')
s=s[:b]+r"""
__global__ void scatter_word27(const unsigned char *src,unsigned char *dst,
    const int *id,const int *slot,const float2 *h,unsigned *valid,int *counts){
    const int e=blockIdx.y,s=slot[e],lane=threadIdx.x%32,warp=threadIdx.x/32;
    const int word=blockIdx.x;
    __shared__ unsigned needed;
    if(!warp){
        const float2 v=h[e*2048+word*32+lane];
        unsigned bits=__ballot_sync(0xffffffffu,v.x!=0 || v.y!=0);
        if(!lane){
            unsigned todo=bits ? bits & ~atomicOr(valid+s*64+word,bits) : 0u;
            needed=todo;
            if(counts && todo) atomicAdd(counts+e,__popc(todo));
        }
    }
    __syncthreads();
    unsigned todo=needed;
    for(int skip=0;skip<warp && todo;skip++) todo&=todo-1;
    while(todo){
        int g=word*32+__ffs(todo)-1;
        {
            const unsigned char *p=src+size_t(id[e])*3342336+1769472+g*768;
            unsigned char *q=dst+size_t(s)*3342336+1671168+g;
            #pragma unroll
            for(int k=0;k<6;k++){
                unsigned v=reinterpret_cast<const unsigned*>(p)[k*32+lane];
                #pragma unroll
                for(int j=0;j<4;j++) q[((k*32+lane)*4+j)*2048]=static_cast<unsigned char>(v>>(8*j));
            }
        }
        for(int i=0;i<4;i++) todo&=todo-1;
    }
}
"""+s[b:]
s=s.replace("if(partial==2){",r"""
        if(partial==3){
            scatter_word27<<<dim3(64,20),128,0,stream>>>((const unsigned char*)dev,(unsigned char*)dst,
                ids+i,slots+i,h,valid,counts?counts+i:nullptr);
        } else if(partial==2){""")
Path(".stream-lab/w2word27.cu").write_text(s,encoding="utf-8")
