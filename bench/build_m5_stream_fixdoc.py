"""Use identical 256-token document panels with one fixed MTP draft."""
from pathlib import Path
import build_m5_stream_doccombo

for arm in ("base","combo"):
    src = Path(f".stream-lab/m5_resident_doc{arm}.cu").read_text(encoding="utf-8")
    if src.count("e.spec_fixed!=-1")!=1:
        raise ValueError("unexpected adaptive check")
    Path(f".stream-lab/m5_resident_fixdoc{arm}.cu").write_text(
        src.replace("e.spec_fixed!=-1","e.spec_fixed!=1"),encoding="utf-8")
