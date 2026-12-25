"""Same binary, predeclared linear layer scale vs uniform, unseen tasks."""
from pathlib import Path
import json
import build_m5_stream_fixdoc
from build_m5_stream_costinputs import prompts

src = Path(".stream-lab/m5_resident_fixdoccombo.cu").read_text(encoding="utf-8")
a = src.index("    const std::vector<std::vector<int>> panel = ")
b = src.index(";",a)
src = src[:a]+"    const std::vector<std::vector<int>> panel = {"+",".join(prompts)+"}"+src[b:]
fit = json.loads(Path("bench/m5_stream_cuda_layercost.json").read_bytes())
tables = []
for budget in ("16","full"):
    group = fit[budget]
    vector = group["scales"][group["labels"].index("linear")]
    if len(vector)!=28 or not all(type(v)==int and 1<=v<=64 for v in vector):
        raise ValueError("unverified scales")
    tables.append("{"+",".join(map(str,vector))+",0}")
anchor = "__device__ uint8_t pilot_credit[29*512];"
start = "    for (int seq=0;seq<16;++seq) {"
for old,new in (
    (anchor,anchor+"\n__constant__ unsigned pilot_layer_cost[29];"),
    ("count*scale*128u/length","count*pilot_layer_cost[blockIdx.x]*128u/length"),
    (start,"    const unsigned fitted[2][29]={"+",".join(tables)+"};"+r"""
    const bool weighted = std::getenv("M5_LAYER_COST")!=nullptr;
    unsigned selected[29]={};
    for (int i=0;i<28;++i) selected[i]=weighted ? fitted[e.pt.etot<4096 ? 0 : 1][i] : scale;
    CK(cudaMemcpyToSymbol(pilot_layer_cost,selected,sizeof selected));
    fprintf(stderr,"weighted layer cost %d\n",int(weighted));
"""+start)):
    if src.count(old)!=1:
        raise ValueError(old)
    src = src.replace(old,new)
Path(".stream-lab/m5_resident_costdoc.cu").write_text(src,encoding="utf-8")
