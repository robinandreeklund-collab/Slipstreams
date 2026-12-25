"""Diagnostic split transfers: start the normal W1 kernel while W2 is in flight."""
from pathlib import Path
from build_m5_stream_prefcheck import src


def once(anchor, replacement):
    global src
    if src.count(anchor) != 1:
        raise ValueError(anchor)
    src = src.replace(anchor, replacement)


anchor = "__global__ void k_fetchl("
once(anchor, r"""
// The two half-open intervals cover the full cached record including scales.
static_assert((e1c+e1s)%16==0 && eBYTES%16==0);
template<bool second>
__global__ void pilot_half(const uint8_t *const *src, uint8_t *const *dst, const int *count) {
    constexpr int start = second ? (e1c+e1s)/16 : 0;
    constexpr int stop = second ? eBYTES/16 : (e1c+e1s)/16;
    const int first = blockDim.x*blockIdx.x+threadIdx.x;
    const int step = blockDim.x*gridDim.x;
    const int n = *count;
    for (int j=0; j<n; ++j) {
        const auto *s = reinterpret_cast<const uint4 *>(src[j]);
        auto *d = reinterpret_cast<uint4 *>(dst[j]);
        for (int i=start+first; i<stop; i+=step) d[i]=s[i];
    }
}
""" + anchor)
anchor = "    cudaStream_t side = nullptr;"
once(anchor, """    bool halves = getenv("M5_HALVES") != nullptr;
    cudaStream_t refill = nullptr;
    cudaEvent_t w1_ready = nullptr, w2_ready = nullptr;
    int half_sites = 0;
""" + anchor)
anchor = "        CK(cudaStreamCreate(&side));"
once(anchor, """        CK(cudaStreamCreate(&refill));
        CK(cudaEventCreateWithFlags(&w1_ready, cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&w2_ready, cudaEventDisableTiming));
""" + anchor)
a = src.index("        pre_mark(2); k_fetchl<<<fork_fetch_blocks")
b = src.index("        k_rms<<<",a)
old = src[a:b]
once(old, """        if (halves && P==2) {
            if (exp_mode || share_exp || time_forks || pre_trace) die("unsupported halves configuration");
            ++half_sites;
            pilot_half<false><<<fork_fetch_blocks,BT,0,sm>>>(dfsrc,dfdst,dfn);
            CK(cudaEventRecord(w1_ready,sm));
            CK(cudaStreamWaitEvent(refill,w1_ready,0));
            pilot_half<true><<<fork_fetch_blocks,BT,0,refill>>>(dfsrc,dfdst,dfn);
            CK(cudaEventRecord(w2_ready,refill));
            k_exp1<<<dim3(mEK * (mEH / 32), P), 32 * ET, 0, sm>>>(dep, zq, ehall, bf, act_quant);
            CK(cudaStreamWaitEvent(sm,w2_ready,0));
            k_exp2<<<dim3(mEL, P), 32 * mEK, 0, sm>>>(dep, ehall, r);
        } else {
""" + old + "        }\n")
anchor = '    if (at.size()<2) die("short response");'
once(anchor, r'''    fprintf(stderr,"half sites %d %d\n",int(e.halves),e.half_sites);
''' + anchor)
Path(".stream-lab/m5_resident_halves.cu").write_text(src,encoding="utf-8")
