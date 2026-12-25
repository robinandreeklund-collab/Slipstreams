from pathlib import Path
import build_m5_stream_w2cold as gen

src=Path(".stream-lab/w2cold.cu").read_text(encoding="utf-8")
a=gen.src.index("__global__ void k_exp2(")
b=gen.src.index("\n}",a)+2
body=gen.src[a:gen.src.index("    if (lane == 0)",a)]+"    if (!lane) r[row]=(float)a;\n}"
body=body.replace("const EP *epp","const uint8_t *base").replace("const EP &ep = epp[blockIdx.y];","const uint8_t *expert=base+blockIdx.y*3342336;").replace("blockIdx.y * mEK * mEH","blockIdx.y * mEH").replace("ep.p[k]","expert")
src=src[:src.index('#include "m5_stream_w2stage.cu"')]+"""
namespace m5 {
"""+body+"""
}
#include "m5_stream_w2stage.cu"
__global__ void restore(const unsigned char *src,unsigned char *dst){
    int e=blockIdx.y, j=blockIdx.x*256+threadIdx.x;
    src+=e*3342336;
    dst+=e*3342336;
    if(j<1671168/16) ((uint4*)dst)[j]=((const uint4*)src)[j];
    if(j<98304/16) ((uint4*)(dst+3244032))[j]=((const uint4*)(src+1671168))[j];
    if(j<1572864/4){
        int row=j/512, p=4*(j%512);
        unsigned v=0;
        #pragma unroll
        for(int i=0;i<4;i++) v|=unsigned(src[1769472+(p+i)*768+row])<<(8*i);
        ((unsigned*)(dst+1671168))[j]=v;
    }
}
"""+src[src.index('extern "C" __declspec(dllexport) int cold'):]
src=src[:src.index("    w2<<<")]+"""
    auto *weights=(unsigned char*)dst;
    if(mode){
        restore<<<dim3(1536,count),256,0,stream>>>(weights,(unsigned char*)tmp);
        weights=(unsigned char*)tmp;
    }
    m5::k_exp2<<<dim3(768,count),32,0,stream>>>(weights,(float*)h,out);
    return int(cudaGetLastError());
}
"""
Path(".stream-lab/w2exact.cu").write_text(src,encoding="utf-8")
