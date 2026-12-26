"""Build a four-layer lossless W2 sidecar experiment, no model files modified."""
from pathlib import Path
src=Path("engine/m5.cu").read_text(encoding="utf-8")
def replace(a,b):
    global src
    assert src.count(a)==1,a
    src=src.replace(a,b)
replace('#ifdef M5_ROW2_RESIDENT\n#include "m5_scale_row2.h"','#include "m5_scale_row2.h"\n#ifdef M5_ROW2_RESIDENT')
anchor="template<bool second>\n__global__ void k_fetch_part"
replace(anchor,r'''
constexpr int side_stride=768+768*32;
static_assert(e2s==98304 && e2c==1572864 && mE==512 && mEL==768);
__device__ unsigned side_stats[4]; // escapes, errors, launches, experts
template<bool check> __global__ void stage_side(const uint8_t *base,uint8_t *packed,uint8_t *esc) {
    int row=blockIdx.x*8+threadIdx.x/32,lane=threadIdx.x%32;
    int expert=row/768,r=row%768;
    uint8_t *p=packed+expert*side_stride;
    auto raw=base+size_t(expert)*eBYTES+e1c+e1s+e2c;
    unsigned q=reinterpret_cast<const unsigned*>(raw)[r*32+lane];
    if constexpr(check) {
        if(m5_row2_scale_word(p,768,32,r,lane,esc)!=q) atomicAdd(side_stats+1,1u);
    } else {
        unsigned lo=255,hi=0;
        for(int j=0;j<4;j++) { unsigned x=(q>>(8*j))&255u; lo=min(lo,x); hi=max(hi,x); }
        lo=__reduce_min_sync(0xffffffff,lo);
        hi=__reduce_max_sync(0xffffffff,hi);
        uint8_t *d=p+768+r*32;
        if(!lo || hi-lo>3) {
            unsigned idx=lane?0:atomicAdd(side_stats,1u);
            idx=__shfl_sync(0xffffffff,idx,0);
            if(idx>=65536) { if(!lane) atomicAdd(side_stats+1,1u); return; }
            reinterpret_cast<unsigned*>(esc)[idx*32+lane]=q;
            if(!lane) p[r]=0;
            d[lane]=lane<2 ? uint8_t(idx>>(8*lane)):0;
        } else {
            if(!lane) p[r]=uint8_t(lo);
            unsigned v=0;
            for(int j=0;j<4;j++) v|=(((q>>(8*j))&255u)-lo)<<(2*j);
            d[lane]=uint8_t(v);
        }
    }
}
__global__ void side_w2(const uint8_t *const *src,uint8_t *const *dst,const int *count,
                         const uint8_t *base,const uint8_t *packed,const uint8_t *esc) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    int n=*count;
    if(!i) { atomicAdd(side_stats+2,1u); atomicAdd(side_stats+3,unsigned(n)); }
    for(int e=0;e<n;e++) {
        const auto *s=src[e];
        auto *d=dst[e]+e1c+e1s;
        size_t off=size_t(s)-size_t(base);
        if(off>=mE*eBYTES || off%eBYTES) { if(!i) atomicAdd(side_stats+1,1u); return; }
        const auto *meta=packed+(off/eBYTES)*side_stride;
        unsigned delta=0,b=0;
        if(i<e2s/16) {
            delta=reinterpret_cast<const unsigned*>(meta+768)[i];
            b=meta[i/8];
        }
        for(int j=i;j<e2c/16;j+=blockDim.x*gridDim.x)
            reinterpret_cast<uint4*>(d)[j]=reinterpret_cast<const uint4*>(s+e1c+e1s)[j];
        if(i<e2s/16) {
            unsigned v[4];
            #pragma unroll
            for(int k=0;k<4;k++) {
                unsigned u=(delta>>(8*k))&255u;
                unsigned spread=(u&3u)|((u&12u)<<6)|((u&48u)<<12)|((u&192u)<<18);
                v[k]=b?b*0x01010101u+spread:m5_row2_scale_word(meta,768,32,i/8,4*(i%8)+k,esc);
            }
            reinterpret_cast<uint4*>(d+e2c)[i]=make_uint4(v[0],v[1],v[2],v[3]);
        }
    }
}
'''+anchor)
anchor="    void warm_graphs(bool fixed_warmup = false) {"
replace(anchor,r'''    uint8_t *side_host=nullptr,*side_device=nullptr,*side_esc=nullptr;
    void side_prepare() {
        if(!card_on || !split_refill || !file_read || edev.size()!=29 || fork_fetch_blocks!=64)
            die("unsupported sidecar pilot");
        const double t=now_s();
        CK(cudaHostAlloc(&side_host,size_t(4)*mE*side_stride,cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer(&side_device,side_host,0));
        CK(cudaMalloc(&side_esc,65536*128));
        for(int j=0;j<4;j++) {
            if(!edev[24+j]) die("missing expert layer");
            stage_side<false><<<mE*768/8,256,0,sm>>>(edev[24+j],side_device+j*mE*side_stride,side_esc);
        }
        CK(cudaStreamSynchronize(sm));
        unsigned status[4];
        CK(cudaMemcpyFromSymbol(status,side_stats,sizeof(status)));
        if(status[1]) die("exception overflow");
        for(int j=0;j<4;j++)
            stage_side<true><<<mE*768/8,256,0,sm>>>(edev[24+j],side_device+j*mE*side_stride,side_esc);
        CK(cudaStreamSynchronize(sm));
        CK(cudaMemcpyFromSymbol(status,side_stats,sizeof(status)));
        if(status[1]) die("sidecar mismatch");
        fprintf(stderr,"m5: sidecar verified %zu bytes %u escapes %.3f ms\n",size_t(4)*mE*e2s,status[0],(now_s()-t)*1e3);
    }
'''+anchor)
anchor="            k_fetch_part<true><<<fork_fetch_blocks,BT,0,refill>>>(dfsrc,dfdst,dfn);"
replace(anchor,'''            if(side_device && B.layer>=24 && B.layer<28)
                side_w2<<<fork_fetch_blocks,BT,0,refill>>>(dfsrc,dfdst,dfn,edev[B.layer],side_device+(B.layer-24)*mE*side_stride,side_esc);
            else '''+anchor.strip())
anchor="    if (spec) warm = true;"
replace(anchor,'''    if(getenv("M5_SIDE_W2") && !strcmp(getenv("M5_SIDE_W2"),"1")) e.side_prepare();
'''+anchor)
anchor='    if (e.split_refill) fprintf(stderr,'
replace(anchor,r'''    unsigned pilot[4];
    CK(cudaMemcpyFromSymbol(pilot,side_stats,sizeof(pilot)));
    fprintf(stderr,"m5: sidecar counts %u %u %u\n",pilot[1],pilot[2],pilot[3]);
    if(pilot[1]) die("invalid sidecar transfer");
'''+anchor)
Path(".stream-lab/m5_sidefour.cu").write_text(src,encoding="utf-8")
