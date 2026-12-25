"""Three policies in one CUDA binary, same prompts, weights and placement."""
from pathlib import Path
import build_m5_stream_doccombo

src = Path(".stream-lab/m5_resident_doccombo.cu").read_text(encoding="utf-8")
if src.count("e.spec_fixed!=-1")!=1:
    raise ValueError("unmatched adaptive check")
src = src.replace("e.spec_fixed!=-1","(e.spec_fixed!=-1 && e.spec_fixed!=1)")
anchor = "    for (int seq=0;seq<16;++seq) {"
if src.count(anchor)!=1:
    raise ValueError("unmatched loop")
src = src.replace(anchor,r'''    fprintf(stderr,"policy fixed=%d copy=%d\n",e.spec_fixed,e.copy_min);
'''+anchor)
Path(".stream-lab/m5_resident_policy.cu").write_text(src,encoding="utf-8")
