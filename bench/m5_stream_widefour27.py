"""Long-prompt versions of the dense W2 demand probe and selective refill."""
import m5_stream_shortmap27 as probe
from m5_stream_shortfour27 import build

lab=probe.lab
dest=lab/"widemap27"
dest.mkdir(exist_ok=True)
s,e=probe.sources(lab/"wideeos27")
(dest/"serve_m5.cu").write_text(s,encoding="utf-8")
(dest/"m5_scratch27.cu").write_text(e,encoding="utf-8")
(lab/"build-widemap27.cmd").write_text(
    (lab/"build-wideeos27.cmd").read_text().replace("wideeos27","widemap27"),encoding="ascii")
build("widefour27",(0,1,2,4),wide=True)
