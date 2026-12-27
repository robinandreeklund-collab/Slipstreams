"""Enable per-round confidence tracing in the offline pilot."""
from pathlib import Path
from m5_stream_splitgrid27 import replace_once
import m5_stream_widegate27

lab=Path(".stream-lab")
src=lab/"widegate27"
dest=lab/"widebins27"
dest.mkdir(exist_ok=True)
s=replace_once((src/"serve_m5.cu").read_text(encoding="utf-8"),
               "sv.e.threshold27=", "sv.e.spec_log=true; sv.e.threshold27=")
(dest/"serve_m5.cu").write_text(s,encoding="utf-8")
(dest/"m5_scratch27.cu").write_bytes((src/"m5_scratch27.cu").read_bytes())
(lab/"build-widebins27.cmd").write_text(
    (lab/"build-widegate27.cmd").read_text().replace("widegate27","widebins27"),encoding="ascii")
