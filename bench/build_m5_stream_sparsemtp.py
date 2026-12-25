"""Diagnostic only: allow split W1/W2 refills in a four-row MTP verification."""
from pathlib import Path
import subprocess

src=subprocess.check_output(["git","cat-file","blob","4941d47:engine/m5.cu"]).decode("utf-8")
for anchor,change in (
        ("if (split_refill && P == 2) {","if (split_refill && (P == 2 || (snapping && P == 4 && spec_fixed == 3))) {"),
        ("!e.prefill_side || e.spec_fixed != 1 || e.copy_min",
         "!e.prefill_side || (e.spec_fixed != 1 && e.spec_fixed != 3) || e.copy_min"),
        ("requires --prefill-side --spec-fixed 1 --copy-min","requires --prefill-side --spec-fixed 1 or 3 --copy-min")):
    if src.count(anchor)!=1:
        raise ValueError(anchor)
    src=src.replace(anchor,change)
Path(".stream-lab/m5_sparsemtp.cu").write_text(src,encoding="utf-8")
