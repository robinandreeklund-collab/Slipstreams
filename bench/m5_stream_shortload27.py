"""Offline-only 24-block copy with fixed stride and independent uint4 reads."""
from pathlib import Path
from m5_stream_splitgrid27 import replace_once
import m5_stream_shortgrid27

lab=Path(".stream-lab")
src=lab/"shortgrid27"
dest=lab/"shortload27"
dest.mkdir(exist_ok=True)
s=(src/"serve_m5.cu").read_text(encoding="utf-8")
e=(src/"m5_scratch27.cu").read_text(encoding="utf-8")
anchor="        sv.e.split_grid27 = atoi(grid27);"
s=replace_once(s,anchor,anchor+r"""
        const char *tile=getenv("M5_TILE27");
        if (sv.e.split_grid27!=24 || !tile || (strcmp(tile,"0") && strcmp(tile,"4") && strcmp(tile,"17"))) return 2;
        sv.e.tile27=atoi(tile);
        fprintf(stderr,"m5: tile27 mode=%d\n",sv.e.tile27);
""")
anchor="    int split_grid27 = fork_fetch_blocks;"
e=replace_once(e,anchor,"    int tile27=0;\n"+anchor)
anchor="template<bool second>\n__global__ void k_fetch_part"
e=replace_once(e,anchor,"template<bool second, int tile=0>\n__global__ void k_fetch_part")
e=replace_once(e,"    const int step = blockDim.x*gridDim.x;\n    const int n = g_fetch_skip ? 0 : *count;","    const int n = g_fetch_skip ? 0 : *count;")
anchor="        for (int i=start+first; i<stop; i+=step) d[i]=s[i];"
e=replace_once(e,anchor,r"""
        if constexpr (tile==0) {
            const int step=blockDim.x*gridDim.x;
            for (int i=start+first; i<stop; i+=step) d[i]=s[i];
        } else {
            constexpr int stride=24*BT;
            static_assert(stop-start==17*stride && (tile==4 || tile==17));
            #pragma unroll 1
            for(int k=0;k+tile<=17;k+=tile) {
                uint4 v[tile];
                #pragma unroll
                for(int q=0;q<tile;++q) v[q]=s[start+first+(k+q)*stride];
                #pragma unroll
                for(int q=0;q<tile;++q) d[start+first+(k+q)*stride]=v[q];
            }
            if constexpr (tile==4) d[start+first+16*stride]=s[start+first+16*stride];
        }
""")
for half,stream in (("false","sm"),("true","refill")):
    launch=f"k_fetch_part<{half}><<<split_grid27,BT,0,{stream}>>>(dfsrc,dfdst,dfn);"
    def variant(n):
        return launch.replace(f"<{half}>",f"<{half},{n}>").replace("split_grid27","24")
    e=replace_once(e,launch,f"if (tile27==4) {variant(4)}\n            else if (tile27==17) {variant(17)}\n            else {launch}")
(dest/"serve_m5.cu").write_text(s,encoding="utf-8")
(dest/"m5_scratch27.cu").write_text(e,encoding="utf-8")
(lab/"build-shortload27.cmd").write_text(
    (lab/"build-shortgrid27.cmd").read_text().replace("shortgrid27","shortload27"),encoding="ascii")
