"""Diagnostic only. Pay the first draft then narrow verification on low confidence."""
from pathlib import Path
src=Path("engine/m5.cu").read_text(encoding="utf-8")
anchor="            // the round: the anchor and n drafts"
if src.count(anchor)!=1:
    raise ValueError("speculative loop changed")
src=src.replace(anchor,"""            if (depth==1 && !copy && !recording && n==1 && conf[0]<0.50f) n=0;
"""+anchor)
Path(".stream-lab/m5_gate50.cu").write_text(src,encoding="utf-8")
