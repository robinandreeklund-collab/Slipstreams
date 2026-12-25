"""Diagnostic exact-width short text prefill. No service or prefix cache."""
from pathlib import Path
import build_m5_stream_resident

src = Path(".stream-lab/m5_resident_credit.cu").read_text(encoding="utf-8")
marker = "    e.setup(longest +"
before = "        const int limit = visual && visual_bmax ? visual_bmax : bmax;"
if src.count(marker)!=1 or src.count(before)!=1:
    raise ValueError("unmatched CLI")
src = src.replace(marker,'''    if (longest>160) die("short panel only");
    e.bmax=160;
''' + marker)
src = src.replace(before,before+'''
        // Single pass only on a fresh context. Keep standard decode windows.
        if (!visual && pos==0 && limit==160 && left>=64 && left<=160 &&
            etot>=2*mE && left<=size_t(aTOPK) && left<=size_t(ctx)) return int(left);''')
Path(".stream-lab/m5_resident_exact.cu").write_text(src,encoding="utf-8")
