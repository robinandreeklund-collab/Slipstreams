"""Offline-only one-pass short text variants with existing CUDA expert paths."""
from pathlib import Path
from m5_stream_splitgrid27 import replace_once
import m5_stream_wideeos27 as eos

lab=Path(".stream-lab")
src=lab/"wideeos27"
dest=lab/"shortpass27"
dest.mkdir(exist_ok=True)
anchor="    sv.e.setup(sv.ctx + (sv.spec ? m5::bVR + 2 : 0));"
s=replace_once((src/"serve_m5.cu").read_text(encoding="utf-8"),anchor,r"""
    const char *path27=getenv("M5_SHORT_PASS27");
    if (!path27 || (strcmp(path27,"0") && strcmp(path27,"1") && strcmp(path27,"2")) ||
        !sv.e.scratch27 || script.empty() || sv.e.bmax!=256) return 2;
    sv.e.one_pass=atoi(path27)>0;
    sv.e.prefill_side=atoi(path27)==2;
    fprintf(stderr,"m5: shortpass27 mode=%s\n",path27);
"""+anchor)
anchor="            if (!j->prompt.empty() && j->max_tokens > 0) sv.serve(j);"
s=replace_once(s,anchor,r"""
            if (j->prompt.size()<64 || j->prompt.size()>256) return 2;
"""+anchor)
anchor="        sv.e.use_write(); return 0;"
s=replace_once(s,anchor,r"""
        fprintf(stderr,"m5: shortpass27 forks=%d\n",sv.e.prefill_forks);
"""+anchor)
(dest/"serve_m5.cu").write_text(s,encoding="utf-8")
(dest/"m5_scratch27.cu").write_bytes((src/"m5_scratch27.cu").read_bytes())
(lab/"build-shortpass27.cmd").write_text(
    (lab/"build-wideeos27.cmd").read_text().replace("wideeos27","shortpass27"),encoding="ascii")
