"""Use the engine's maximum supported width, still in a diagnostic CLI."""
from pathlib import Path
import build_m5_stream_chunkcli as chunk

anchor = "one_pass && !visual && limit == 384"
if chunk.src.count(anchor)!=1:
    raise ValueError("unmatched balanced chunks")
src = chunk.src.replace(anchor,anchor.replace("384","512"))
Path(".stream-lab/m5_resident_maxchunk.cu").write_text(src,encoding="utf-8")
