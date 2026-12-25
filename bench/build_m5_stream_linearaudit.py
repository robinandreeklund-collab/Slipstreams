"""Single combined route dump, after the last request only."""
from pathlib import Path
import build_m5_stream_linear

src = Path(".stream-lab/m5_resident_linear.cu").read_text(encoding="utf-8")
for old,new in (("|| !rrec_file.empty())","|| rrec_file.empty())"),
                ("    if (rrec_d) {","    if (rrec_d && seq==15) {")):
    if src.count(old)!=1:
        raise ValueError(old)
    src = src.replace(old,new)
Path(".stream-lab/m5_resident_linearaudit.cu").write_text(src,encoding="utf-8")
