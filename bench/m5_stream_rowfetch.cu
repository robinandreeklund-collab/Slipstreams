#include <cuda_runtime.h>
#include "../engine/m5_scale_row2.h"

// One half of an expert at a time, restoring the original layout on device.
constexpr int codes=1572864, scales=98304, compact=28672;
template<bool packed, int rows>
__global__ void fetch(const unsigned char *src, unsigned char *dst, const unsigned char *esc, int count) {
    int i=blockDim.x*blockIdx.x+threadIdx.x, step=blockDim.x*gridDim.x;
    for(int e=0;e<count;e++) {
#ifdef ROWFETCH_LIST
        const auto *s=reinterpret_cast<const unsigned char *const *>(src)[e];
        auto *d=reinterpret_cast<unsigned char *const *>(dst)[e];
#else
        const auto *s=src+size_t(e)*(codes+(packed?compact:scales));
        auto *d=dst+size_t(e)*(codes+scales);
#endif
#ifdef ROWFETCH_EARLY
        // Issue independent metadata reads before the much longer code copy.
        // One thread restores four 32-bit words. 4096-row planes use six
        // words/row, so a group can straddle two rows.
        static_assert(scales/16<=64*256);
        [[maybe_unused]] constexpr int words=scales/(4*rows);
        [[maybe_unused]] const auto *meta=s+codes;
        [[maybe_unused]] unsigned delta=0,lo=0,hi=0;
        if constexpr(packed) {
            if(i<scales/16) {
                delta=reinterpret_cast<const uint32_t*>(meta+rows)[i];
                lo=meta[(4*i)/words];
                hi=meta[(4*i+3)/words];
            }
        }
#endif
        for(int j=i;j<(packed?codes:codes+scales)/16;j+=step)
            reinterpret_cast<uint4*>(d)[j]=reinterpret_cast<const uint4*>(s)[j];
        if constexpr(packed) {
#ifdef ROWFETCH_EARLY
            if(i<scales/16) {
                uint32_t v[4];
                #pragma unroll
                for(int k=0;k<4;++k) {
                    const unsigned j=4*i+k,r=j/words;
                    const unsigned base=(r==4*i/words)?lo:hi;
                    const unsigned u=(delta>>(8*k))&255u;
                    const unsigned spread=(u&3u)|((u&12u)<<6)|((u&48u)<<12)|((u&192u)<<18);
                    v[k]=base?base*0x01010101u+spread:m5_row2_scale_word(meta,rows,words,r,j%words,esc);
                }
                reinterpret_cast<uint4*>(d+codes)[i]=make_uint4(v[0],v[1],v[2],v[3]);
            }
#else
            constexpr int words=scales/(4*rows);
            for(int j=i;j<scales/4;j+=step)
                reinterpret_cast<uint32_t*>(d+codes)[j]=m5_row2_scale_word(s+codes,rows,words,j/words,j%words,esc);
#endif
        }
    }
}

extern "C" __declspec(dllexport) int rowfetch(cudaStream_t stream,const unsigned char *src,
    unsigned char *dst,const unsigned char *esc,int count,int rows,int packed,int blocks) {
    if(!src || !dst || !esc || count<0 || count>512 || (blocks!=64 && blocks!=128)) return -1;
    if(rows==4096) {
        if(packed) fetch<true,4096><<<blocks,256,0,stream>>>(src,dst,esc,count);
        else fetch<false,4096><<<blocks,256,0,stream>>>(src,dst,esc,count);
    } else if(rows==768) {
        if(packed) fetch<true,768><<<blocks,256,0,stream>>>(src,dst,esc,count);
        else fetch<false,768><<<blocks,256,0,stream>>>(src,dst,esc,count);
    } else return -2;
    return int(cudaGetLastError());
}
