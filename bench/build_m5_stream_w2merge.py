"""Native cache, stage only missing pairs then merge changed tiles."""
from pathlib import Path
import build_m5_stream_w2cache

s=Path(".stream-lab/w2cache.cu").read_text(encoding="utf-8")
a=s.index("__global__ void restore")
b=s.index("__global__ void prime",a)
s=s[:a]+"""
__global__ void merge_pairs(const int *slots,const unsigned char *src,unsigned char *dst){
    int e=blockIdx.y;
    src+=e*3342336;
    unsigned bits=((const unsigned*)src)[blockIdx.x%64];
    if(!bits) return;
    dst+=slots[e]*3342336+1671168;
    __shared__ unsigned tile[32][33];
    int row0=(blockIdx.x/64)*32,p0=(blockIdx.x%64)*32;
    int x=threadIdx.x%32,y=threadIdx.x/32;
    #pragma unroll
    for(int i=0;i<4;i++){
        int p=y*4+i;
        tile[x][p]=(bits&(1u<<p)) ? src[1769472+(p0+p)*768+row0+x] : 0;
    }
    __syncthreads();
    int r=threadIdx.x/8,p=(threadIdx.x%8)*4;
    if(!((bits>>p)&15)) return;
    unsigned v=0,mask=0;
    #pragma unroll
    for(int i=0;i<4;i++){
        v|=tile[r][p+i]<<(8*i);
        if(bits&(1u<<(p+i))) mask|=255u<<(8*i);
    }
    auto &word=((unsigned*)dst)[(row0+r)*512+(p0+p)/4];
    word=(word&~mask)|v;
}
"""+s[b:]
for old,new in (
    ("dst[slot[e]*stride+j]", "dst[slot[e]*stride+j+(partial && j>=104448 ? 98304 : 0)]"),
    ("if(counts && lane==0)", "if(!lane) atomicOr(((unsigned*)(dst+e*stride))+pair/32,bit);\n    if(counts && lane==0)"),
    ("dst[s*stride+j","dst[e*stride+j"),
    ("            refill<<<","            cudaMemset2DAsync(tmp,3342336,0,256,10,stream);\n            refill<<<"),
    ("((const uint4*)dev,dst,ids+i,slots+i,h","((const uint4*)dev,(uint4*)tmp,ids+i,slots+i,h"),
    ("restore<<<dim3(1536,10),256,0,stream>>>(slots+i,(const unsigned char*)dst,tmp);","merge_pairs<<<dim3(1536,10),256,0,stream>>>(slots+i,tmp,(unsigned char*)dst);"),
    ("partial?nullptr:slots+i,partial?tmp:","slots+i,")):
    if old not in s:
        raise ValueError(old)
    s=s.replace(old,new)
Path(".stream-lab/w2merge.cu").write_text(s,encoding="utf-8")
