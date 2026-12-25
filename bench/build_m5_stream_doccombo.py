"""Longer adaptive generations. Original 512 schedule vs exact final chunk + retention."""
from pathlib import Path
import build_m5_stream_dockeep as retained
import build_m5_stream_doctail as tail

for arm,src in (("docbase",retained.docs.src),("doccombo",retained.src)):
    if arm=="doccombo":
        if src.count(tail.old)!=1:
            raise ValueError("unmatched scheduler")
        src = src.replace(tail.old,"            return std::min(limit,(int)left);")
    for anchor in ("greedy!=96","greedy=96;"):
        if src.count(anchor)!=1:
            raise ValueError(anchor)
        src = src.replace(anchor,anchor.replace("96","256"))
    Path(f".stream-lab/m5_resident_{arm}.cu").write_text(src,encoding="utf-8")
