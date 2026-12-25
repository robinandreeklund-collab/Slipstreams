"""Build an isolated copy of engine/m5.cu placement. No model or service linkage."""
from pathlib import Path
import hashlib

source = Path("engine/m5.cu").read_text(encoding="utf-8")
body = source[source.index("struct EP {"):source.index("__global__ void k_revisit(")]
core = body[body.index("template<bool Revisit = false>"):]
credit = core.replace("void place_core(", "void place_credit(").replace(
    "PlaceTab t, int li,", "PlaceTab t, const uint8_t* credits, int li,")
for old,new in (
    ("if (t.ref) t.ref[pl] = 1;", "(void)0;"),
    ("uint32_t stamp = t.used[i];", """uint32_t stamp = t.used[i];
            if (stamp == clk) continue;
            stamp += t.ref[i];"""),
    ("if ((uint32_t)(b >> 32) == clk)", "if (t.used[pl] == clk)"),
    ("t.used[pl] = clk; place[e] = pl;", "t.used[pl] = clk; place[e] = pl; t.ref[pl] = credits[li*mE+e];"),
):
    if credit.count(old)!=1:
        raise ValueError("unexpected place_core revision: "+old)
    credit = credit.replace(old,new)
header = """#include <cuda_runtime.h>
#include <stdint.h>
constexpr int mE=512, mEK=10;
// Small synthetic stride. Pointers are checked but no expert payload is loaded.
constexpr size_t eBYTES=16;
"""
wrapper = r"""
template<bool Credit>
__global__ void bench_place(PlaceTab t, const uint8_t* credits, int li, const int* ids,
        const float* w, int n, EP* ep, const uint8_t** src, uint8_t** dst, int* fn) {
    if constexpr(Credit) place_credit(t,credits,li,ids,w,n,ep,src,dst,fn);
    else place_core(t,li,ids,w,n,ep,src,dst,fn);
}

extern "C" __declspec(dllexport) int launch_place(cudaStream_t stream,int credit,int tokens,
        int* place,int* owner,uint32_t* used,uint32_t* clock,uint8_t* ref,
        uint8_t** pool,uint8_t** host,unsigned long long* use,int* stat,
        const uint8_t* credits,const int* ids,const float* w,EP* ep,const uint8_t** src,
        uint8_t** dst,int* misses) {
    if(tokens==0 || tokens>256 || tokens < -512) return -1;
    PlaceTab t{};
    t.place=place; t.owner=owner; t.used=used; t.clock=clock; t.ref=credit?ref:nullptr;
    t.pool=pool; t.host=host; t.use=use; t.stat=stat; t.ecap=4032; t.etot=4032;
    int rounds=tokens<0 ? -tokens*28 : 28;
    int n=tokens<0 ? 10 : tokens*10;
    for(int r=0;r<rounds;++r) {
        if(credit) bench_place<true><<<1,512,0,stream>>>(t,credits,r%28,ids+r*n,w,n,ep,src,dst,misses+r);
        else bench_place<false><<<1,512,0,stream>>>(t,credits,r%28,ids+r*n,w,n,ep,src,dst,misses+r);
    }
    return int(cudaGetLastError());
}
"""
out = Path(".stream-lab/m5_stream_place.cu")
out.write_text(header+body+credit+wrapper,encoding="utf-8")
print(hashlib.sha256(body.encode()).hexdigest())

# Separate binary for measured mapped-host traffic. Only decode carries payload.
fetch = source[source.index("__global__ void k_fetchl("):source.index("}          // the experts in the order")+1]
assert "g_fetch_skip" in fetch
traffic = wrapper.replace("launch_place(", "launch_traffic(").replace(
    "    }\n    return int(cudaGetLastError());",
    "        if(tokens<0) k_fetchl<<<128,256,0,stream>>>(src,dst,misses+r);\n    }\n    return int(cudaGetLastError());")
assert traffic.count("k_fetchl<<<")==1
real = header[:header.index("// Small synthetic")]+"constexpr size_t eBYTES=3342336;\n__device__ int g_fetch_skip=0;\n"
Path(".stream-lab/m5_stream_traffic.cu").write_text(real+body+credit+fetch+traffic,encoding="utf-8")
