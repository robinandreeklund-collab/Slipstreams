"""Stage the standalone CLI source for the prefill route audit."""
from pathlib import Path

src = Path("engine/m5.cu").read_bytes()
if src.count(b'if (a == "--prefill-side")') != 1:
    raise ValueError("unexpected prefill-side CLI")
Path(".stream-lab/m5_prefaudit.cu").write_bytes(src)
