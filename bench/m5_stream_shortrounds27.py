"""Diagnostic-only CUDA round trace, one tiny D2D snapshot per verification."""
from pathlib import Path
from m5_stream_splitgrid27 import replace_once
import m5_stream_shortfull27

lab=Path(".stream-lab")
src=lab/"shortfull27"
dest=lab/"shortrounds27"
dest.mkdir(exist_ok=True)
s=(src/"serve_m5.cu").read_text(encoding="utf-8")
e=(src/"m5_scratch27.cu").read_text(encoding="utf-8")
anchor="    long long sp_rounds = 0,"
e=replace_once(e,anchor,r"""
    int *trace27=nullptr;
    int kept27[512]={}, width27[512]={};
    double verify27[512]={};
"""+anchor)
anchor="            const double dv = ms(tv); const int w = n + 1; sp_tver += dv;"
e=replace_once(e,anchor,anchor+r"""
            if(trace27) {
                if(sp_rounds>=512) die("round trace overflow");
                kept27[sp_rounds]=k; width27[sp_rounds]=w; verify27[sp_rounds]=dv;
                CK(cudaMemcpyAsync(trace27+4*sp_rounds,pt.stat,4*sizeof(int),cudaMemcpyDeviceToDevice,sm));
            }
""")
anchor="        std::ifstream f(script); std::string line; int n = 0;"
s=replace_once(s,anchor,r"""
        if (!sv.fetch_stats || !sv.e.card_on) return 2;
        CK(cudaMalloc((void**)&sv.e.trace27,512*4*sizeof(int)));
"""+anchor)
anchor="                const FetchStats after = fetch_snapshot();"
s=replace_once(s,anchor,anchor+r"""
                if(e.trace27) {
                    int counters[512][4];
                    CK(cudaMemcpy(counters,e.trace27,e.sp_rounds*4*sizeof(int),cudaMemcpyDeviceToHost));
                    long long prev=before.card_fetches, choices=before.card_choices;
                    for(int i=0;i<e.sp_rounds;i++) {
                        long long now=e.cstat[1]+counters[i][1], selected=e.cstat[3]+counters[i][3];
                        fprintf(stderr,"round27 %s %d %d %d %lld %lld %.6f\n",job->id.c_str(),i,
                            e.width27[i],e.kept27[i],now-prev,selected-choices,e.verify27[i]);
                        prev=now; choices=selected;
                    }
                }
""")
(dest/"serve_m5.cu").write_text(s,encoding="utf-8")
(dest/"m5_scratch27.cu").write_text(e,encoding="utf-8")
(lab/"build-shortrounds27.cmd").write_text(
    (lab/"build-shortfull27.cmd").read_text().replace("shortfull27","shortrounds27"),encoding="ascii")
