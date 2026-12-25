"""Probe intermediate widths selected by GPU cache replay, keeping wide scratch."""
from pathlib import Path
from build_m5_stream_sparsewide import src

anchor='strcmp(test,"16") && strcmp(test,"32")'
if src.count(anchor)!=1:
    raise ValueError("unexpected sparse width parser")
src=src.replace(anchor,'strcmp(test,"10") && strcmp(test,"12")')
Path(".stream-lab/m5_sparsemid.cu").write_text(src,encoding="utf-8")
