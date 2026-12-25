from pathlib import Path
import build_m5_stream_w2exact
p=Path(".stream-lab/w2exact.cu")
s=p.read_text()
a=s.index("__global__ void restore")
b=s.index('extern "C"',a)
s=s[:a]+"""
__global__ void restore(const unsigned char *src,unsigned char *dst){
    int e=blockIdx.y, j=blockIdx.x*256+threadIdx.x;
    src+=e*3342336;
    dst+=e*3342336;
    if(j<1671168/16) ((uint4*)dst)[j]=((const uint4*)src)[j];
    if(j<98304/16) ((uint4*)(dst+3244032))[j]=((const uint4*)(src+1671168))[j];
    __shared__ unsigned tile[32][33];
    int row0=(blockIdx.x/64)*32,p0=(blockIdx.x%64)*32;
    int x=threadIdx.x%32,y=threadIdx.x/32;
    #pragma unroll
    for(int i=0;i<4;i++)
        tile[x][y*4+i]=src[1769472+(p0+y*4+i)*768+row0+x];
    __syncthreads();
    int r=threadIdx.x/8,p=(threadIdx.x%8)*4;
    unsigned v=0;
    #pragma unroll
    for(int i=0;i<4;i++) v|=tile[r][p+i]<<(8*i);
    ((unsigned*)(dst+1671168))[(row0+r)*512+(p0+p)/4]=v;
}
"""+s[b:]
Path(".stream-lab/w2tile.cu").write_text(s,encoding="utf-8")
