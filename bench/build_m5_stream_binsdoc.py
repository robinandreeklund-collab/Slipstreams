"""Diagnostic-only breakdown of fork timestamps by trunk layer and misses."""
from pathlib import Path
import build_m5_stream_forkdoc

def instrument_bins(src):
    for old,new in (
        ("ForkWidth width[bMaxVR + 1];", "ForkWidth by_layer[28], by_misses[21], width[bMaxVR + 1];"),
        ("void k_fork_sum(int width, const int *count)", "void k_fork_sum(int width, const int *count, int layer)"),
        ("k_fork_sum<<<1, 1, 0, sm>>>(P, dfn);", "k_fork_sum<<<1, 1, 0, sm>>>(P, dfn, B.layer);"),
        ("k_fork_sum<<<1, 1, 0, sm>>>(1, dfn);", "k_fork_sum<<<1, 1, 0, sm>>>(1, dfn, B.layer);"),
        ("    w.fetch += fetch;", """    w.fetch += fetch;
    if (layer<0 || layer>=28 || *count<0 || *count>20) { ++g_fork_times.bad; return; }
    #pragma unroll
    for(int bucket=0;bucket<2;++bucket) {
        auto &v=bucket ? g_fork_times.by_misses[*count] : g_fork_times.by_layer[layer];
        ++v.layers; v.misses+=*count; v.fetch+=fetch;
        v.exposed+=fetch<late ? fetch : late;
    }"""),
        ('        if (e.mtp_graph) fprintf(stderr,',r'''        for (int j=0;j<49;++j) {
            const auto &v=j<28 ? ft.by_layer[j] : ft.by_misses[j-28];
            fprintf(stderr,"pilot_bucket %d %llu %llu %llu %llu\n",j,v.layers,v.misses,v.exposed,v.fetch);
        }
        if (e.mtp_graph) fprintf(stderr,''')):
        if src.count(old)!=1:
            raise ValueError(old)
        src = src.replace(old,new)
    return src


for arm in ("base","combo"):
    src = Path(f".stream-lab/m5_resident_forkdoc{arm}.cu").read_text(encoding="utf-8")
    if arm=="base":
        mark = "e.spec_reset(); e.spec_read(prompt);"
        if src.count(mark)!=1:
            raise ValueError("unmatched prefill end")
        src = src.replace(mark,mark+r"""
        CK(cudaDeviceSynchronize());
        int read_stats[4];
        CK(cudaMemcpy(read_stats,e.pt.stat,sizeof read_stats,cudaMemcpyDeviceToHost));
        fprintf(stderr,"prompt stats %d %d %d\n",seq,read_stats[1],read_stats[3]);""")
    src = instrument_bins(src)
    Path(f".stream-lab/m5_resident_binsdoc{arm}.cu").write_text(src,encoding="utf-8")
