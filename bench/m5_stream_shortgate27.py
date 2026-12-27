"""Offline gate test. One draft, verify only anchor below a fixed confidence."""
from pathlib import Path
from m5_stream_splitgrid27 import replace_once
import m5_stream_shortfull27

lab=Path(".stream-lab")
src=lab/"shortfull27"
dest=lab/"shortgate27"
dest.mkdir(exist_ok=True)
s=(src/"serve_m5.cu").read_text(encoding="utf-8")
e=(src/"m5_scratch27.cu").read_text(encoding="utf-8")
anchor="    long long sp_rounds = 0,"
e=replace_once(e,anchor,"    float threshold27=0;\n"+anchor)
anchor="            // the round: the anchor and n drafts"
e=replace_once(e,anchor,"            if (depth==1 && !copy && !recording && n==1 && conf[0]<threshold27) n=0;\n"+anchor)
anchor="        std::ifstream f(script); std::string line; int n = 0;"
s=replace_once(s,anchor,r"""
        const char *gate=getenv("M5_GATE27");
        if (!gate || (strcmp(gate,"0") && strcmp(gate,"30") && strcmp(gate,"50"))) return 2;
        sv.e.threshold27=atoi(gate)/100.0f;
        fprintf(stderr,"m5: gate27 threshold=%s\n",gate);
"""+anchor)
(dest/"serve_m5.cu").write_text(s,encoding="utf-8")
(dest/"m5_scratch27.cu").write_text(e,encoding="utf-8")
(lab/"build-shortgate27.cmd").write_text(
    (lab/"build-shortfull27.cmd").read_text().replace("shortfull27","shortgate27"),encoding="ascii")
