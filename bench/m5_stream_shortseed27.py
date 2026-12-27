"""Seed existing per-slot decode credit with current prompt router frequency."""
from pathlib import Path
from m5_stream_splitgrid27 import replace_once
import m5_stream_shortpass27 as original

lab=Path(".stream-lab")
src=lab/"shortpass27"
dest=lab/"shortseed27"
dest.mkdir(exist_ok=True)
s=(src/"serve_m5.cu").read_text(encoding="utf-8")
s=replace_once(s,"        int disabled27=0;",r"""
        const char *seed=getenv("M5_SHORT_SEED27");
        if (!seed || (strcmp(seed,"0") && strcmp(seed,"16") && strcmp(seed,"32"))
            || !e.one_pass || !e.pt.use) m5::die("unsupported prompt seed");
        int disabled27=atoi(seed);
        CK(cudaMemset(e.pt.use,0,29*512*sizeof(unsigned long long)));
        fprintf(stderr,"m5: shortseed27 scale=%d\n",disabled27);
""")
e=(src/"m5_scratch27.cu").read_text(encoding="utf-8")
e=replace_once(e,"            if (hit_active) atomicExch(&miss[e],-1);",
               "            if (hit_active==1) atomicExch(&miss[e],-1);")
anchor="        *fn = M; t.stat[1] += M; t.stat[2] += M > 0; t.stat[3] += N;"
e=replace_once(e,"    if (tid == 0) {\n"+anchor,r"""
    // One thread per expert after all placements. Never retain the MTP layer.
    // Prompt counts come solely from this request. All current slots remain
    // protected from eviction by the original split pilot's timestamp check.
    if (hit_active>1 && li<28 && N>=64*mEK) {
        const int pl=place[tid];
        if (pl>=0 && t.used[pl]==clk) {
            unsigned count=unsigned(t.use[li*mE+tid]);
            hit_credit[pl]=uint8_t(min(255u,count*unsigned(hit_active)*128u/unsigned(N/mEK)));
        }
    }
    if (tid == 0) {
"""+anchor)
(dest/"serve_m5.cu").write_text(s,encoding="utf-8")
(dest/"m5_scratch27.cu").write_text(e,encoding="utf-8")
(lab/"build-shortseed27.cmd").write_text(
    (lab/"build-shortpass27.cmd").read_text().replace("shortpass27","shortseed27"),encoding="ascii")
