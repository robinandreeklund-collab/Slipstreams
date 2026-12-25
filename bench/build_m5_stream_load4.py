"""Diagnostic-only CUDA copy with four independent vector loads per thread."""
from pathlib import Path
import build_m5_stream_gridoc as grid

src = grid.src
kernel = r"""
__global__ void fetch4(const uint8_t *const *src, uint8_t *const *dst, const int *count) {
    const int n=g_fetch_skip ? 0 : *count;
    constexpr int words=eBYTES/16;
    const int stride=gridDim.x*blockDim.x;
    for (int j=0;j<n;++j) {
        const uint4 *s=(const uint4 *)src[j];
        uint4 *d=(uint4 *)dst[j];
        int i=blockIdx.x*blockDim.x+threadIdx.x;
        for (;i+3*stride<words;i+=4*stride) {
            uint4 a=s[i], b=s[i+stride], c=s[i+2*stride], e=s[i+3*stride];
            d[i]=a; d[i+stride]=b; d[i+2*stride]=c; d[i+3*stride]=e;
        }
        for (;i<words;i+=stride) d[i]=s[i];
    }
}
struct CopyProbe { const uint8_t *src[3]; uint8_t *dst[3]; int n,bad; };
__global__ void probe_init(CopyProbe *p,PlaceTab t,uint8_t *buf) {
    p->n=3; p->bad=0;
    for(int j=0;j<3;++j) {
        p->src[j]=t.host[j]+(511-j)*eBYTES;
        p->dst[j]=buf+(2-j)*eBYTES;
    }
}
__global__ void probe_check(CopyProbe *p) {
    for(int j=0;j<3;++j)
        for(size_t i=blockIdx.x*blockDim.x+threadIdx.x;i<eBYTES/4;i+=gridDim.x*blockDim.x)
            if (((const unsigned*)p->src[j])[i]!=((unsigned*)p->dst[j])[i]) atomicExch(&p->bad,1);
}
"""
probe = r"""    CK(cudaDeviceSynchronize());
    CopyProbe *probe=nullptr;
    uint8_t *scratch=nullptr;
    CK(cudaMalloc(&probe,sizeof(CopyProbe)));
    CK(cudaMalloc(&scratch,3*eBYTES));
    CK(cudaMemset(scratch,0xa5,3*eBYTES));
    probe_init<<<1,1>>>(probe,e.pt,scratch);
    fetch4<<<16,BT>>>(probe->src,probe->dst,&probe->n);
    probe_check<<<128,BT>>>(probe);
    int bad=1;
    CK(cudaMemcpy(&bad,&probe->bad,sizeof bad,cudaMemcpyDeviceToHost));
    CK(cudaFree(scratch)); CK(cudaFree(probe));
    if (bad) die("four-load readback mismatch");
    fprintf(stderr,"load4 verified %d\n",int(e.load4));
"""
anchor = "__global__ void k_fetchl("
call = "k_fetchl<<<fork_fetch_blocks, BT, 0, sm>>>(dfsrc, dfdst, dfn);"
for before,after,n in (
    (anchor,kernel+anchor,1),
    ("    int fork_fetch_blocks = getenv(", '    bool load4 = getenv("M5_PILOT_LOAD4")!=nullptr;\n    int fork_fetch_blocks = getenv(',1),
    ("e.fork_fetch_blocks!=128","e.fork_fetch_blocks!=16",1),
    (call,"if (load4) fetch4<<<fork_fetch_blocks,BT,0,sm>>>(dfsrc,dfdst,dfn); else "+call,2),
    (grid.anchor,probe+grid.anchor,1)):
    if src.count(before)!=n:
        raise ValueError(before)
    src = src.replace(before,after)
Path(".stream-lab/m5_resident_load4.cu").write_text(src,encoding="utf-8")
