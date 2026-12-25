"""Preserve full 512-token chunks and collapse just the final partial chunk."""
from pathlib import Path
import build_m5_stream_docs as docs

src = docs.src
old = """            const int passes = ((int)left + limit - 1) / limit;
            return ((int)left + passes - 1) / passes;"""
if src.count(old)!=1:
    raise ValueError("unmatched scheduler")
src = src.replace(old,"            return std::min(limit,(int)left);")
Path(".stream-lab/m5_resident_doctail.cu").write_text(src,encoding="utf-8")
