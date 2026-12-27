"""Same short prompt pilot at 8 and 20 GB to bound the role of cache capacity."""
from pathlib import Path
from m5_stream_splitgrid27 import replace_once
import m5_stream_shortseed27

lab=Path(".stream-lab")
src=lab/"shortseed27"
dest=lab/"shortfull27"
dest.mkdir(exist_ok=True)
s=replace_once((src/"serve_m5.cu").read_text(encoding="utf-8"),
               "e.pt.etot!=2436)","e.pt.etot!=2436 && e.pt.etot!=5974)")
(dest/"serve_m5.cu").write_text(s,encoding="utf-8")
(dest/"m5_scratch27.cu").write_bytes((src/"m5_scratch27.cu").read_bytes())
(lab/"build-shortfull27.cmd").write_text(
    (lab/"build-shortseed27.cmd").read_text().replace("shortseed27","shortfull27"),encoding="ascii")
