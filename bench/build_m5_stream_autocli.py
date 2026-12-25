"""ABBA with normal MTP policy over 16 distinct fresh chat prompts."""
from pathlib import Path
import build_m5_stream_second

marker = "    const std::vector<std::vector<int>> panel = "
for first,second,output in (("base","secondbase","autobase"),("linear","secondlinear","autolinear")):
    def source(name):
        return Path(f".stream-lab/m5_resident_{name}.cu").read_text(encoding="utf-8")
    def inputs(text):
        return text.split(marker,1)[1].split(";",1)[0][1:-1]
    src = source(second)
    prompts = inputs(source(first))+","+inputs(src)
    if prompts.count("{")!=16 or src.count("panel[seq%8]")!=1 or src.count("e.spec_fixed!=1")!=1:
        raise ValueError("unmatched CLI")
    a = src.index(marker)
    src = src[:a]+marker+"{"+prompts+"}"+src[src.index(";",a):]
    src = src.replace("panel[seq%8]","panel[seq]").replace("e.spec_fixed!=1","e.spec_fixed!=-1")
    Path(f".stream-lab/m5_resident_{output}.cu").write_text(src,encoding="utf-8")
