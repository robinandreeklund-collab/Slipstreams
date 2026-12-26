"""Combine the two verified CLI forks, requiring a unique shared insertion point."""
from pathlib import Path
import m5_stream_hitpilot as hit
import m5_stream_gate50 as gate

anchor="            // the round: the anchor and n drafts"
original=Path("engine/m5.cu").read_text(encoding="utf-8")
before,after=original.split(anchor)
if not gate.src.startswith(before) or not gate.src.endswith(anchor+after):
    raise ValueError("unexpected verifier changes")
hit.replace(anchor,gate.src[len(before):-len(after)])
Path(".stream-lab/m5_gatehit.cu").write_text(hit.src,encoding="utf-8")
