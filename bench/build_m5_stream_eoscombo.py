"""Use the combined diagnostic engine on 11 complete, scored answers."""
from pathlib import Path
import build_m5_stream_doccombo
import build_m5_stream_functional as panel

for arm,out in (("docbase","eosbase"),("doccombo","eoscombo")):
    src = Path(f".stream-lab/m5_resident_{arm}.cu").read_text(encoding="utf-8")
    a = src.index("    const std::vector<std::vector<int>> panel = ")
    b = src.index(";",a)
    src = src[:a]+"    const std::vector<std::vector<int>> panel = {"+",".join(panel.prompts)+"}"+src[b:]
    if src.count("seq<16;")!=1 or len(panel.prompts)!=11:
        raise ValueError("unexpected panel")
    src = src.replace("seq<16;","seq<11;")
    Path(f".stream-lab/m5_resident_{out}.cu").write_text(src,encoding="utf-8")
