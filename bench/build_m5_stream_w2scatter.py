"""Read 8 input channels at a time, scatter words into a native cache."""
from pathlib import Path
import build_m5_stream_w2merge
s=Path(".stream-lab/w2merge.cu").read_text(encoding="utf-8")
s=s[:s.index("__global__ void merge_pairs")]+s[s.index("__global__ void prime"):]
a=s.index("__global__ void refill")
b=s.index('extern "C"',a)
s=s[:a]+"""
__global__ void scatter_words(const unsigned *src,unsigned *dst,const int *id,const int *slot,
                     const float2 *h,unsigned *valid,int *counts){
    int e=blockIdx.y,s=slot[e],g=blockIdx.x;
    __shared__ int need;
    if(!threadIdx.x){
        bool active=false;
        #pragma unroll
        for(int p=0;p<4;p++){
            float2 v=h[e*2048+4*g+p];
            active|=v.x!=0 || v.y!=0;
        }
        unsigned bit=1u<<(g%32);
        need=active && !(atomicOr(valid+s*64+g/32,bit)&bit);
        if(need && counts) atomicAdd(counts+e,4);
    }
    __syncthreads();
    if(!need) return;
    #pragma unroll
    for(int row=threadIdx.x;row<768;row+=256)
        dst[s*835584+417792+row*512+g]=src[id[e]*835584+442368+g*768+row];
}
"""+s[b:]
a=s.index("            cudaMemset2DAsync")
b=s.index("        }",a)
s=s[:a]+"""            scatter_words<<<dim3(512,10),256,0,stream>>>((const unsigned*)dev,(unsigned*)dst,ids+i,slots+i,h,valid,counts?counts+i:nullptr);
"""+s[b:]
Path(".stream-lab/w2scatter.cu").write_text(s,encoding="utf-8")
