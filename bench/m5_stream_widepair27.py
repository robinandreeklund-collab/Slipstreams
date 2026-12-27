"""Alternate the verifier per offline request, with a complementary second pass."""
from pathlib import Path
from m5_stream_splitgrid27 import replace_once
import m5_stream_widegate27

lab=Path(".stream-lab")
src=lab/"widegate27"
dest=lab/"widepair27"
dest.mkdir(exist_ok=True)
s=(src/"serve_m5.cu").read_text(encoding="utf-8")
anchor="        while (std::getline(f, line)) {"
s=replace_once(s,anchor,anchor+r"""
            if (n>=8 || (strcmp(gate,"0") && strcmp(gate,"50"))) return 2;
            bool select27 = (n%4==1 || n%4==2) ^ (atoi(gate)==50);
            sv.e.threshold27=select27 ? 0.5f : 0.0f;
            fprintf(stderr,"m5: paired27 request=%d gate=%d\n",n,select27 ? 50 : 0);
""")
(dest/"serve_m5.cu").write_text(s,encoding="utf-8")
(dest/"m5_scratch27.cu").write_bytes((src/"m5_scratch27.cu").read_bytes())
(lab/"build-widepair27.cmd").write_text(
    (lab/"build-widegate27.cmd").read_text().replace("widegate27","widepair27"),encoding="ascii")
