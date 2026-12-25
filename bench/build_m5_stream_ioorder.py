"""Diagnostic GPU CLI. Preserve every destination, reorder only read-only file I/O."""
from pathlib import Path

src=Path("engine/m5.cu").read_text(encoding="utf-8")

def once(a,b):
    global src
    if src.count(a)!=1:
        raise ValueError(a)
    src=src.replace(a,b)


anchor="                // The release uses lexical IDs."
once(anchor,'''                const char *layout = getenv("M5_PILOT_FILL");
                if (!layout || (strcmp(layout,"stock") && strcmp(layout,"single") && strcmp(layout,"sorted")))
                    die("invalid fill mode");
                if (todo.size()!=14848 || !map_experts || file_order) die("unsupported fill layout");
                const bool single = strcmp(layout,"stock")!=0;
'''+anchor)
if src.count("if (file_order) {")!=2:
    raise ValueError("unexpected file order branches")
src=src.replace("if (file_order) {","if (single) {")
anchor="                    std::sort(todo.begin(), todo.end(),"
once(anchor,'                    if (!strcmp(layout,"sorted")) '+anchor.lstrip())
anchor="                packed_experts = todo.size();"
once(anchor,r'''                fprintf(stderr,"pilot fill %s %zu %.6f\n",layout,todo.size(),
                        std::chrono::duration<double>(std::chrono::steady_clock::now()-f0).count());
'''+anchor)
anchor="__global__ void k_fetchl("
assert src.count(anchor)==1
src=src.replace(anchor,r'''
__global__ void audit_fill_bytes(const uint4 *ref, const uint4 *mapped, unsigned *bad) {
    unsigned differences=0;
    for (size_t j=blockIdx.x*blockDim.x+threadIdx.x; j<eBYTES/16; j+=gridDim.x*blockDim.x) {
        const uint4 a=ref[j], b=mapped[j];
        differences|=(a.x^b.x)|(a.y^b.y)|(a.z^b.z)|(a.w^b.w);
    }
    if (differences) atomicOr(bad,differences);
}
''' +anchor)
anchor="                packed_experts = todo.size();"
assert src.count(anchor)==1
src=src.replace(anchor,r'''
                if (getenv("M5_VERIFY_FILL")) {
                    static_assert(eBYTES%16==0);
                    uint8_t *ref=nullptr;
                    unsigned *bad=nullptr, host_bad=0;
                    CK(cudaMalloc((void **)&ref,eBYTES));
                    CK(cudaMalloc((void **)&bad,sizeof(unsigned)));
                    CK(cudaMemsetAsync(bad,0,sizeof(unsigned),sm));
                    unsigned long long bytes=0;
                    const size_t spans[4]={e1c,e1s_raw,e2c,e2s_raw};
                    for (const auto &t : todo) {
                        const int l=t.first, id=t.second;
                        if (!edev[l] || !ehave[l][id]) die("missing mapped expert");
                        const ERec &x=experts[layers[l].first+id];
                        size_t at=0;
                        for (int k=0;k<4;++k) {
                            const auto &s=shards.at(x.shard[k]);
                            if (x.bytes[k]!=spans[k] || x.off[k]<s.header ||
                                !m5_pack_range_valid(x.off[k],spans[k],s.map.n)) die("invalid reference tensor");
                            CK(cudaMemcpyAsync(ref+at,s.map.p+x.off[k],spans[k],cudaMemcpyHostToDevice,sm));
                            at+=spans[k];
                        }
                        if (at!=eBYTES) die("short reference");
                        audit_fill_bytes<<<128,256,0,sm>>>((const uint4*)ref,(const uint4*)(edev[l]+(size_t)id*eBYTES),bad);
                        CK(cudaStreamSynchronize(sm));
                        for(int k=0;k<4;++k)
                            (void)VirtualUnlock((void*)(shards[x.shard[k]].map.p+x.off[k]),spans[k]);
                        bytes+=at;
                    }
                    CK(cudaMemcpy(&host_bad,bad,sizeof(unsigned),cudaMemcpyDeviceToHost));
                    CK(cudaFree(bad)); CK(cudaFree(ref));
                    if (host_bad) die("cached expert differs from original tensors");
                    fprintf(stderr,"GPU fill verification %zu %llu bytes identical\n",todo.size(),bytes);
                }
''' +anchor)
Path(".stream-lab/m5_ioorder.cu").write_text(src,encoding="utf-8")
