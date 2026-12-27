"""Test split-copy launch sizes that evenly divide one MXFP4 projection."""
from pathlib import Path
from m5_stream_splitgrid27 import replace_once
import m5_stream_shortgate27

lab=Path(".stream-lab")
src=lab/"shortgate27"
dest=lab/"shortgrid27"
dest.mkdir(exist_ok=True)
s=(src/"serve_m5.cu").read_text(encoding="utf-8")
s=replace_once(s,'strcmp(grid27, "32")','strcmp(grid27, "24") && strcmp(grid27, "34") && strcmp(grid27, "32")')
s=replace_once(s,"M5_SPLIT_GRID27=32|48|64|96","M5_SPLIT_GRID27=24|32|34|48|64|96")
e=(src/"m5_scratch27.cu").read_text(encoding="utf-8")

anchor="    constexpr int start = second ? (e1c+e1s)/16 : 0;"
e=replace_once(e,anchor,'    static_assert(e1c+e1s==408*BT*16 && eBYTES==2*(e1c+e1s),"split geometry");\n'+anchor)
(dest/"serve_m5.cu").write_text(s,encoding="utf-8")
(dest/"m5_scratch27.cu").write_text(e,encoding="utf-8")
(lab/"build-shortgrid27.cmd").write_text(
    (lab/"build-shortgate27.cmd").read_text().replace("shortgate27","shortgrid27"),encoding="ascii")
