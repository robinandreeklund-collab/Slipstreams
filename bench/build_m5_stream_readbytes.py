"""Instrument the exact staged file-read candidate, leaving its loader untouched."""
from pathlib import Path
from m5_stream_fill_audit import instrument

lab=Path(".stream-lab")
src=(lab/"m5_fileread.cu").read_text(encoding="utf-8")
if src.count('if (a == "--file-read")')!=1:
    raise ValueError("missing file reader")
(lab/"m5_readbytes.cu").write_text(instrument(src),encoding="utf-8")
