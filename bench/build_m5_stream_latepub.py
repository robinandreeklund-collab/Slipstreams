"""Diagnostic 64-bit placement: defer per-victim publication to end of loop."""
from pathlib import Path
import build_m5_stream_fixdoc

src = Path(".stream-lab/m5_resident_fixdoccombo.cu").read_text(encoding="utf-8")
a = src.index("        using Key = unsigned long long;")
b = src.index("    if (tid == 0) {\n        *fn = M;",a)
part = src[a:b]
old = """        }
        __syncthreads();
        }
    }
"""
if not part.endswith(old) or part.count("__syncthreads();")!=3:
    raise ValueError("unexpected victim loop")
# One thread alone mutates placement and eviction records. All other
# threads use private keys after the initial snapshot. The next winner
# reduction already has a barrier before shared 'chosen' can be reused.
part = part[:-len(old)]+"""        }
        }
        // Publish all slot assignments before gathering expert pointers.
        __syncthreads();
    }
"""
Path(".stream-lab/m5_resident_latepub.cu").write_text(src[:a]+part+src[b:],encoding="utf-8")
