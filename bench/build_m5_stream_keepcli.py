"""Single binary to isolate retention from the eviction kernel and batching."""
from pathlib import Path
import build_m5_stream_widecli

src = Path(".stream-lab/m5_resident_widelinear.cu").read_text(encoding="utf-8")
for anchor,replace in (
    ("__device__ uint8_t pilot_credit", "__device__ unsigned pilot_scale;\n__device__ uint8_t pilot_credit"),
    ("const unsigned scale=t.etot<4096 ? 16u : 32u;", "const unsigned scale=pilot_scale;"),
    ("    for (int seq=0;seq<16;++seq) {", """    const unsigned scale = std::getenv("M5_PILOT_KEEP") ? (e.pt.etot<4096 ? 16u : 32u) : 0u;
    CK(cudaMemcpyToSymbol(pilot_scale,&scale,sizeof scale));
    fprintf(stderr,"pilot retention %u\\n",scale);
    for (int seq=0;seq<16;++seq) {"""),
    ("greedy!=96","greedy!=256"),("greedy=96;","greedy=256;")):
    if src.count(anchor)!=1:
        raise ValueError(anchor)
    src = src.replace(anchor,replace)
Path(".stream-lab/m5_resident_keep.cu").write_text(src,encoding="utf-8")
