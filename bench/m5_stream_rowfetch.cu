#include <cuda_runtime.h>
#include "../engine/m5_scale_row2.h"

// One half of an expert at a time, restoring the original layout on device.
constexpr int codes=1572864, scales=98304, compact=28672;
template<bool packed, int rows>
__global__ void fetch(const unsigned char *src, unsigned char *dst, const unsigned char *esc, int count) {
    int i=blockDim.x*blockIdx.x+threadIdx.x, step=blockDim.x*gridDim.x;
    for(int e=0;e<count;e++) {
        const auto *s=src+size_t(e)*(codes+(packed?compact:scales));
        auto *d=dst+size_t(e)*(codes+scales);
        for(int j=i;j<(packed?codes:codes+scales)/16;j+=step)
            reinterpret_cast<uint4*>(d)[j]=reinterpret_cast<const uint4*>(s)[j];
        if constexpr(packed) {
            constexpr int words=scales/(4*rows);
            for(int j=i;j<scales/4;j+=step)
                reinterpret_cast<uint32_t*>(d+codes)[j]=m5_row2_scale_word(s+codes,rows,words,j/words,j%words,esc);
        }
    }
}

extern "C" __declspec(dllexport) int rowfetch(cudaStream_t stream,const unsigned char *src,
    unsigned char *dst,const unsigned char *esc,int count,int rows,int packed,int blocks) {
    if(!src || !dst || !esc || count<1 || count>512 || (blocks!=64 && blocks!=128)) return -1;
    if(rows==4096) {
        if(packed) fetch<true,4096><<<blocks,256,0,stream>>>(src,dst,esc,count);
        else fetch<false,4096><<<blocks,256,0,stream>>>(src,dst,esc,count);
    } else if(rows==768) {
        if(packed) fetch<true,768><<<blocks,256,0,stream>>>(src,dst,esc,count);
        else fetch<false,768><<<blocks,256,0,stream>>>(src,dst,esc,count);
    } else return -2;
    return int(cudaGetLastError());
}
