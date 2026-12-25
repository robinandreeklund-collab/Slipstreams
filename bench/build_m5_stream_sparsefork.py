"""Diagnostic 4-row sparse prefill plus initial dense overlap, stock scratch."""
from pathlib import Path
from build_m5_stream_sparseprobe import src

for before,after in (
    ("prompt.size() > 1280","prompt.size() > 2560"),
    ("at most 1280 prompt tokens","at most 2560 prompt tokens"),
    ("e.prefill_side || !e.file_read", "e.prefill_side!=e.split_refill || e.prefill_side!=e.exact_tail || !e.file_read"),
):
    if src.count(before)!=1:
        raise ValueError(before)
    src=src.replace(before,after)
Path(".stream-lab/m5_sparsefork.cu").write_text(src,encoding="utf-8")
