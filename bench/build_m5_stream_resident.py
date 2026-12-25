"""Generate two diagnostic, resident, single-stream CLIs. No endpoint."""
from pathlib import Path
import hashlib
import json
import struct
import build_m5_stream_credit as credit

keys = "breadth_en dispatch_sv breadth_de dispatch_fr breadth_es dispatch_zh breadth_ja dispatch_ar".split()
prompts = []
for key in keys:
    ids = list(map(int,(Path(".stream-lab")/key/"ids.txt").read_text().split(",")))
    ref = json.loads(Path(f"bench/m5_stream_cuda_fixedbase_{key}.json").read_bytes())
    if (hashlib.sha256(struct.pack(f"<{len(ids)}q",*ids)).hexdigest()!=ref["input_sha256"]
            or not all(0<=i<262144 for i in ids)):
        raise ValueError(key)
    prompts.append("{"+",".join(map(str,ids))+"}")

for arm,src in (("base",Path("engine/m5.cu").read_text(encoding="utf-8")),("credit",credit.src)):
    def patch(marker,code):
        global src
        if src.count(marker)!=1:
            raise ValueError(marker)
        src = src.replace(marker,code)
    patch("    e.setup((int)prompt.size() +",'''    const std::vector<std::vector<int>> panel = {'''+",".join(prompts)+'''};
    if (!spec || greedy!=96 || e.spec_fixed!=1 || !e.use_file.empty() || !rrec_file.empty())
        die("unsupported panel");
    int longest=0;
    for (const auto& p:panel) longest=std::max(longest,(int)p.size());
    e.setup(longest +''')
    start = "    const auto t1 = std::chrono::steady_clock::now();"
    patch(start,'''    for (int seq=0;seq<16;++seq) {
    prompt=panel[seq%8];
    greedy=96;
    CK(cudaDeviceSynchronize());
    for (auto &v:e.cstat) v=0;
''' + start + '''
    e.reset();
''' + ('''    uint8_t zero[29*512]={};
    CK(cudaMemcpyToSymbol(pilot_credit,zero,sizeof zero));
''' if arm=="credit" else ""))
    marker = "    if (!out.empty()) { printf(\"greedy: \");"
    patch(marker,r'''    if (at.size()<2) die("short response");
    fprintf(stderr,"resident %d %.9f %.9f\n",seq,
        std::chrono::duration<double>(tp-t1).count()+at.front(),at.back()-at.front());
''' + marker)
    patch("    return 0;\n}\n#endif\n","    }\n    return 0;\n}\n#endif\n")
    Path(f".stream-lab/m5_resident_{arm}.cu").write_text(src,encoding="utf-8")
