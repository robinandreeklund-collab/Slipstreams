"""Diagnostic-only CUDA timestamps around the split expert transfer and products."""
from pathlib import Path
from m5_stream_splitgrid27 import replace_once
import m5_stream_shortfull27

lab=Path(".stream-lab")
src=lab/"shortfull27"
dest=lab/"shortstamp27"
dest.mkdir(exist_ok=True)
s=(src/"serve_m5.cu").read_text(encoding="utf-8")
e=(src/"m5_scratch27.cu").read_text(encoding="utf-8")
anchor="__global__ void k_fork_stamp(int pos) {"
e=replace_once(e,anchor,r"""
__device__ unsigned long long stamps27[5], totals27[22][7];
__global__ void k_stamp27(int phase, const int *count) {
    unsigned long long v;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));
    if (phase<5) { stamps27[phase]=v; return; }
    // One writer on the expert stream after the join. Phase 2 runs on refill.
    const auto a=stamps27[0], b=stamps27[1], c=stamps27[2], d=stamps27[3], f=stamps27[4];
    auto *t=totals27[unsigned(*count)<=20 ? *count : 21];
    if (a>b || b>c || b>d || c>f || d>f || f>v) { ++t[6]; return; }
    ++t[0]; t[1]+=b-a; t[2]+=c-b; t[3]+=d-b; t[4]+=f-d; t[5]+=v-f;
}
"""+anchor)
for needle,phase in (("++half_sites;",0),
    ("k_fetch_part<false><<<split_grid27,BT,0,sm>>>(dfsrc,dfdst,dfn);",1),
    ("k_fetch_part<true><<<split_grid27,BT,0,refill>>>(dfsrc,dfdst,dfn);",2),
    ("k_exp1<<<dim3(mEK * (mEH / 32), P), 32 * ET, 0, sm>>>(dep, zq, ehall, bf, act_quant);",3),
    ("CK(cudaStreamWaitEvent(sm,w2_ready,0));",4),
    ("k_exp2<<<dim3(mEL, P), 32 * mEK, 0, sm>>>(dep, ehall, r);",5)):
    stream="refill" if phase==2 else "sm"
    start=e.index("        if (split_refill && P == 2) {")
    end=e.index("        } else {",start)
    e=e[:start]+replace_once(e[start:end],needle,needle+f"\n            k_stamp27<<<1,1,0,{stream}>>>({phase},dfn);")+e[end:]
anchor="            int active27=!strcmp(getenv(\"M5_CREDIT27\"),\"116\");"
s=replace_once(s,anchor,r"""
            unsigned long long stamp27[22][7]={};
            CK(cudaMemcpyToSymbol(m5::totals27,stamp27,sizeof(stamp27)));
"""+anchor)
anchor="                const FetchStats after = fetch_snapshot();"
s=replace_once(s,anchor,anchor+r"""
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpyFromSymbol(stamp27,m5::totals27,sizeof(stamp27)));
                for (int j=0;j<22;++j) {
                    auto *p=stamp27[j];
                    if (p[6] || (j==21 && p[0])) m5::die("invalid split timestamps");
                    if (p[0]) fprintf(stderr,"stamp27 %s %d %llu %llu %llu %llu %llu %llu\n",
                        job->id.c_str(),j,p[0],p[1],p[2],p[3],p[4],p[5]);
                }
""")
(dest/"serve_m5.cu").write_text(s,encoding="utf-8")
(dest/"m5_scratch27.cu").write_text(e,encoding="utf-8")
(lab/"build-shortstamp27.cmd").write_text(
    (lab/"build-shortfull27.cmd").read_text().replace("shortfull27","shortstamp27"),encoding="ascii")
