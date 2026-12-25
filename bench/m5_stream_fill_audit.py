"""Inject only a CUDA byte check into an otherwise unchanged CLI."""

def instrument(src):
    anchor="__global__ void k_fetchl("
    if src.count(anchor)!=1: raise ValueError(anchor)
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
    if src.count(anchor)!=1: raise ValueError(anchor)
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
    return src
