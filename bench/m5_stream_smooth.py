"""Diagnostic GPU-only rank threshold and smooth eviction credits."""
from pathlib import Path
src=Path("engine/m5.cu").read_text(encoding="utf-8")
def replace(a,b):
    global src
    assert src.count(a)==1,a
    src=src.replace(a,b)
anchor="template<bool Revisit = false> __device__ __forceinline__ void place_core"
replace(anchor,r'''
__device__ uint8_t smooth_id[29*512],smooth_slot[8192];
__global__ void smooth_init(PlaceTab t,int enabled) {
    int tid=threadIdx.x;
    unsigned keys[28];
    for(int j=0;j<28;++j) keys[j]=unsigned(t.use[tid+j*512]);
    __shared__ unsigned sums[16], threshold;
    if(!tid) threshold=0;
    __syncthreads();
    for(int bit=11;bit>=0;--bit) {
        unsigned trial=threshold|(1u<<bit), count=0;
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
    for(int j=0;j<28;++j) {
        float x=float(keys[j])/max(1u,threshold);
        smooth_id[tid+j*512]=enabled?min(255,__float2int_rn(112.f*log2f(1.f+x))):0;
    }
    __syncthreads();
    for(int i=tid;i<t.etot;i+=512) smooth_slot[i]=t.owner[i]<0?0:smooth_id[t.owner[i]];
}
'''+anchor)
anchor="            const unsigned long long k = ((unsigned long long)stamp << 32)"
replace(anchor,"            if (t.used[i]==clk) continue;\n            stamp+=smooth_slot[i];\n"+anchor)
replace("if ((uint32_t)(b >> 32) == clk) t.stat[0] = 1;","if (t.used[pl] == clk) t.stat[0] = 1;")
anchor="            t.owner[pl] = li * mE + e; t.used[pl] = clk; place[e] = pl;"
replace(anchor,anchor+"\n            smooth_slot[pl]=smooth_id[li*mE+e];")
anchor="            e.spec_read(prompt, 0, &widths, 0, {}, 0, true);"
replace(anchor,anchor+r'''
            if(!e.card_on || e.pt.etot>8192 || e.layers.size()!=29 || !e.use_file.empty() || e.place_clock)
                die("unsupported smooth profile");
            int enabled=getenv("M5_SMOOTH") && !strcmp(getenv("M5_SMOOTH"),"1");
            smooth_init<<<1,512,0,e.sm>>>(e.pt,enabled);
            CK(cudaStreamSynchronize(e.sm));
            fprintf(stderr,"m5: smooth retention %d\n",enabled);''')
Path(".stream-lab/m5_smooth.cu").write_text(src,encoding="utf-8")
