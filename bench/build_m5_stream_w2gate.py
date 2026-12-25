"""Use measured miss threshold, including all outstanding partial hits."""
from pathlib import Path
import build_m5_stream_w2target

s=Path(".stream-lab/m5_resident_w2target.cu").read_text(encoding="utf-8")
for old,new in (
    ("    if(!first){atomicAdd(&pilot_count", "    const bool sparse=*fn>=3;\n    if(!first){atomicAdd(&pilot_count"),
    ("atomicAdd(&pilot_count[idx][1],unsigned(*fn))","atomicAdd(&pilot_count[idx][1],sparse?unsigned(*fn):0u)"),
    ("pilot_valid[idx][e][first]=0;","pilot_valid[idx][e][first]=sparse?0u:~0u;"),
    ("i<110592;i+=", "i<(sparse?110592:208896);i+="),
    ("i+(i>=104448?98304:0)","i+(sparse && i>=104448?98304:0)"),
    ("    fprintf(stderr,\"w2cli %d",r'''    fprintf(stderr,"w2 threshold 3\n");
    fprintf(stderr,"w2cli %d''')):
    if s.count(old)!=1:
        raise ValueError(old)
    s=s.replace(old,new)
Path(".stream-lab/m5_resident_w2gate.cu").write_text(s,encoding="utf-8")
