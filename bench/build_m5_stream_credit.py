"""Generate a diagnostic single-request CUDA CLI in .stream-lab, never modify engine."""
from pathlib import Path
from build_m5_stream_wideplace import wide,credit,helper,core

src = Path("engine/m5.cu").read_text(encoding="utf-8")
rank = r"""
__device__ uint8_t pilot_credit[29*512];
__global__ void pilot_rank(PlaceTab t) {
    // One fresh prompt, no persisted usage. Rank by count then lower ID.
    constexpr int n=28*512;
    int tid=threadIdx.x;
    unsigned keys[28];
    #pragma unroll
    for(int j=0;j<28;++j) {
        int id=tid+512*j;
        keys[j]=(unsigned(t.use[id])<<14)|(16383u-unsigned(id));
    }
    __shared__ unsigned sums[16], threshold;
    if(!tid) threshold=0;
    __syncthreads();
    for(int bit=29;bit>=0;--bit) {
        unsigned trial=threshold|(1u<<bit);
        unsigned count=0;
        #pragma unroll
        for(int j=0;j<28;++j) count+=keys[j]>=trial;
        count=__reduce_add_sync(0xffffffff,count);
        if(!(tid&31)) sums[tid>>5]=count;
        __syncthreads();
        if(tid<32) {
            unsigned total=__reduce_add_sync(0xffffffff,tid<16?sums[tid]:0u);
            if(!tid && total>=unsigned(t.etot*5/6)) threshold=trial;
        }
        __syncthreads();
    }
    #pragma unroll
    for(int j=0;j<28;++j) pilot_credit[tid+512*j]=keys[j]>=threshold?224:0;
    __syncthreads();
    for(int i=tid;i<t.etot;i+=512) t.ref[i]=t.owner[i]<0?0:pilot_credit[t.owner[i]];
}
"""
candidate = wide(credit,True).replace("void place_credit(","void place_core(").replace(
    "PlaceTab t, const uint8_t* credits, int li,", "PlaceTab t, int li,").replace(
    "credits[li*mE+e]","pilot_credit[li*mE+e]")
before = "e.spec_reset(); e.spec_read(prompt);"
after = """if (!e.card_on || e.pt.etot<512 || e.pt.etot>8192 || e.layers.size()!=29 ||
        !e.use_file.empty() || e.place_clock || prompt.size()>32768) die("unsupported diagnostic configuration");
        CK(cudaMemset(e.pt.ref,0,e.pt.etot));
        e.spec_reset(); e.spec_read(prompt);
        CK(cudaDeviceSynchronize());
        pilot_rank<<<1,512>>>(e.pt);
        CK(cudaDeviceSynchronize());"""
if src.count(core)!=1 or src.count(before)!=1:
    raise ValueError("unmatched CLI")
src=src.replace(core,helper+rank+candidate).replace(before,after)
Path(".stream-lab/m5_credit.cu").write_text(src,encoding="utf-8")
