"""Offline-only recency-weighted prompt seeds at fixed total credit mass."""
from pathlib import Path
from m5_stream_splitgrid27 import replace_once
import m5_stream_shortseed27

lab=Path(".stream-lab")
src=lab/"shortseed27"
dest=lab/"shorttail27"
dest.mkdir(exist_ok=True)
s=(src/"serve_m5.cu").read_text(encoding="utf-8")
s=replace_once(s,'strcmp(seed,"32")','strcmp(seed,"32") && strcmp(seed,"4") && strcmp(seed,"8")')
s=replace_once(s,'        int disabled27=atoi(seed);',r"""
        int disabled27=atoi(seed);
        const char *tail=getenv("M5_TAIL27");
        if (!tail || (strcmp(tail,"0") && strcmp(tail,"4"))) m5::die("unsupported tail");
        const int weight=atoi(tail);
        CK(cudaMemcpyToSymbol(m5::tail27,&weight,sizeof(weight)));
        fprintf(stderr,"m5: tail27 weight=%d\n",weight);
""")
e=(src/"m5_scratch27.cu").read_text(encoding="utf-8")
e=replace_once(e,"__device__ int hit_active;","__device__ int hit_active, tail27;")
e=replace_once(e,"\n    miss[tid] = 0;",r"""
    __shared__ unsigned recent27[mE];
    const bool tail_seed=hit_active>1 && li<28 && N>=64*mEK && tail27;
    if (tail_seed) recent27[tid]=0;
    miss[tid] = 0;""")
anchor="        const int e = pix[n], pl = place[e];"
e=replace_once(e,anchor,anchor+r"""
        if (tail_seed && n>=N-16*mEK) atomicAdd(&recent27[e],1u);""")
e=replace_once(e,"count*unsigned(hit_active)*128u/unsigned(N/mEK)",
    "(count+(tail_seed ? recent27[tid]*unsigned(tail27) : 0u))*unsigned(hit_active)*128u/unsigned(N/mEK+16*tail27)")
(dest/"serve_m5.cu").write_text(s,encoding="utf-8")
(dest/"m5_scratch27.cu").write_text(e,encoding="utf-8")
(lab/"build-shorttail27.cmd").write_text(
    (lab/"build-shortseed27.cmd").read_text().replace("shortseed27","shorttail27"),encoding="ascii")
