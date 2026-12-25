"""Stage the same opt-in CUDA CLI used for the file reader pilot."""
from pathlib import Path

src=Path("engine/m5.cu").read_bytes()
for flag in (b"--file-read", b"--split-refill", b"--file-order", b"--prefill-side"):
    if src.count(b'if (a == "'+flag+b'")') != 1:
        raise ValueError(f"missing or duplicate CLI option {flag!r}")
lab=Path(".stream-lab")
lab.mkdir(exist_ok=True)
(lab/"m5_fileread.cu").write_bytes(src)
