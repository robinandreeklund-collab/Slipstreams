"""Instrument the fixed-window control and exact-tail candidate after prefill."""
from pathlib import Path
import build_m5_stream_fixdoc
from build_m5_stream_fork import instrument

for arm in ("base","combo"):
    src = Path(f".stream-lab/m5_resident_fixdoc{arm}.cu").read_text(encoding="utf-8")
    Path(f".stream-lab/m5_resident_forkdoc{arm}.cu").write_text(instrument(src),encoding="utf-8")
