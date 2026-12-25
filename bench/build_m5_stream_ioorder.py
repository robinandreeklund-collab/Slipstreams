"""Diagnostic GPU CLI. Preserve every destination, reorder only read-only file I/O."""
from pathlib import Path

src=Path("engine/m5.cu").read_text(encoding="utf-8")
a=src.index("                std::atomic<size_t> next{0};",src.index("// filled now, by a few threads"))
b=src.index("                packed_experts = todo.size();",a)
body=src[a:b]
assert body.count("VirtualUnlock(")==1
src=src[:a]+r'''
                const char *layout = getenv("M5_PILOT_FILL");
                if (!layout || (strcmp(layout,"stock") && strcmp(layout,"single") && strcmp(layout,"sorted")))
                    die("invalid fill mode");
                if (todo.size()!=14848 || !map_experts) die("unsupported fill layout");
                const bool single = strcmp(layout,"stock")!=0;
                if (single) {
                    const size_t want[4] = {e1c, e1s_raw, e2c, e2s_raw};
                    static_assert(e1c+e1s_raw+e2c+e2s_raw==eBYTES);
                    for (const auto &t : todo) {
                        const ERec &x = experts[layers[t.first].first + t.second];
                        if (x.shard[0]>=shards.size()) die("invalid fill shard");
                        const auto &s=shards[x.shard[0]];
                        if (!s.open || x.off[0]<s.header || !m5_pack_range_valid(x.off[0],eBYTES,s.map.n))
                            die("invalid fill span");
                        size_t at=0;
                        for(int k=0;k<4;++k) {
                            if (x.shard[k]!=x.shard[0] || x.bytes[k]!=want[k] || x.off[k]!=x.off[0]+at)
                                die("non-contiguous expert");
                            at+=want[k];
                        }
                    }
                    if (!strcmp(layout,"sorted")) {
                        std::sort(todo.begin(),todo.end(),[&](const auto &a, const auto &b) {
                            const ERec &x=experts[layers[a.first].first+a.second];
                            const ERec &y=experts[layers[b.first].first+b.second];
                            return std::make_pair(x.shard[0],x.off[0])<std::make_pair(y.shard[0],y.off[0]);
                        });
                    }
                }
''' + body.replace("                        const size_t want[4]",'''                        if (single) {
                            const auto *p=shards[x.shard[0]].map.p+x.off[0];
                            memcpy(elock[li]+(size_t)e*eBYTES,p,eBYTES);
                            (void)VirtualUnlock((void*)p,eBYTES);
                            ehave[li][e]=1;
                            continue;
                        }
                        const size_t want[4]''') + r'''
                fprintf(stderr,"pilot fill %s %zu %.6f\n",layout,todo.size(),
                        std::chrono::duration<double>(std::chrono::steady_clock::now()-f0).count());
''' +src[b:]
assert src.count("if (single) {")==2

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
