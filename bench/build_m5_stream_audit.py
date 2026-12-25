"""Single combined route dump, after the last request only."""
from pathlib import Path
import build_m5_stream_exact

src = Path(".stream-lab/m5_resident_exact.cu").read_text(encoding="utf-8")
for old,new in (("|| !rrec_file.empty())","|| rrec_file.empty())"),
                ("    if (rrec_d) {","    if (rrec_d && seq==15) {")):
    if src.count(old)!=1:
        raise ValueError(old)
    src = src.replace(old,new)
Path(".stream-lab/m5_resident_audit.cu").write_text(src,encoding="utf-8")
