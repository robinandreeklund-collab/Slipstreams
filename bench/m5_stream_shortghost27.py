"""Track decode visits after eviction, per request and expert. Offline pilot."""
from pathlib import Path
from m5_stream_splitgrid27 import replace_once
import m5_stream_shortgate27

lab=Path(".stream-lab")
src=lab/"shortgate27"
dest=lab/"shortghost27"
dest.mkdir(exist_ok=True)
s=(src/"serve_m5.cu").read_text(encoding="utf-8")
e=(src/"m5_scratch27.cu").read_text(encoding="utf-8")
e=replace_once(e,"__device__ int hit_active;",r"""
__device__ int hit_active;
__device__ unsigned ghost27[29*512];
__device__ unsigned horizon27;
""")
anchor="    if (miss[tid]<0) {"
e=replace_once(e,anchor,r"""
    // One lane per distinct routed expert. Age in serialized placement ticks.
    bool restore27=false;
    if (hit_active==1 && horizon27 && li<28 && miss[tid]!=0) {
        const int id=li*mE+tid;
        const unsigned prev=ghost27[id];
        restore27=miss[tid]>0 && prev && clk-prev<=horizon27;
        ghost27[id]=clk;
    }
"""+anchor)
anchor="    // One thread per expert after all placements."
e=replace_once(e,anchor,r"""
    if (restore27) {
        const int pl=place[tid];
        if (pl>=0 && t.used[pl]==clk) hit_credit[pl]=116;
    }
"""+anchor)
anchor='        int disabled27=atoi(seed);'
s=replace_once(s,anchor,anchor+r"""
        const char *history=getenv("M5_GHOST27");
        if (!history || (strcmp(history,"0") && strcmp(history,"464"))) m5::die("unsupported horizon");
        const unsigned horizon=atoi(history);
        CK(cudaMemcpyToSymbol(m5::horizon27,&horizon,sizeof(horizon)));
        void *base27=nullptr;
        CK(cudaGetSymbolAddress(&base27,m5::ghost27));
        CK(cudaMemset(base27,0,29*512*sizeof(unsigned)));
        fprintf(stderr,"m5: ghost27 horizon=%u\n",horizon);
""")
(dest/"serve_m5.cu").write_text(s,encoding="utf-8")
(dest/"m5_scratch27.cu").write_text(e,encoding="utf-8")
(lab/"build-shortghost27.cmd").write_text(
    (lab/"build-shortgate27.cmd").read_text().replace("shortgate27","shortghost27"),encoding="ascii")
