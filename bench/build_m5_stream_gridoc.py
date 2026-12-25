"""Diagnostic-only side-stream transfer grid. No change to prefill fetch."""
from pathlib import Path
import build_m5_stream_fixdoc

src = Path(".stream-lab/m5_resident_fixdoccombo.cu").read_text(encoding="utf-8")
a = src.index("    int fork_fetch_blocks = getenv(")
b = src.index("\n",a)
src = src[:a]+'''    int fork_fetch_blocks = getenv("M5_FORK_FETCH_BLOCKS") ? atoi(getenv("M5_FORK_FETCH_BLOCKS")) : 0;'''+src[b:]
anchor = "    for (int seq=0;seq<16;++seq) {"
if src.count(anchor)!=1:
    raise ValueError("unmatched loop")
src = src.replace(anchor,r'''    if (e.fork_fetch_blocks!=32 && e.fork_fetch_blocks!=64 && e.fork_fetch_blocks!=128)
        die("unverified side grid");
    fprintf(stderr,"side grid %d\n",e.fork_fetch_blocks);
'''+anchor)
Path(".stream-lab/m5_resident_gridoc.cu").write_text(src,encoding="utf-8")
