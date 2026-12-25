"""Diagnostic single-pass prompt with causal per-layer retention."""
from pathlib import Path
import build_m5_stream_exact

src = Path(".stream-lab/m5_resident_exact.cu").read_text(encoding="utf-8")
marker = "    // Score each distinct expert once, including a miss before assignment."
marker = "#ifdef M5_REUSE_EXPERIMENT\n"+marker
rank = "        pilot_rank<<<1,512>>>(e.pt);"
if src.count(marker)!=1 or src.count(rank)!=1:
    raise ValueError("unmatched credit kernel")
src = src.replace(marker, """    // One full prompt visit per trunk layer. No later requests or logits.
    if (N>=64*mEK && li<28) {
        const int id=li*mE+tid;
        const unsigned scale=t.etot<4096 ? 16u : 32u;
        const unsigned val=unsigned(t.use[id])*scale*128u/unsigned(N/mEK);
        const uint8_t c=uint8_t(min(val,255u));
        pilot_credit[id]=c;
        if (place[tid]>=0) t.ref[place[tid]]=c;
        __syncthreads();
    }
""" + marker).replace(rank,"")
Path(".stream-lab/m5_resident_linear.cu").write_text(src,encoding="utf-8")
