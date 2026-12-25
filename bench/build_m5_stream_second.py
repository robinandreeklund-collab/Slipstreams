"""Freeze a second performance panel. Do not touch the sealed confirm split."""
from pathlib import Path
import hashlib
import json
import struct
import build_m5_stream_linear

keys = "dispatch_en breadth_sv dispatch_de breadth_fr dispatch_es breadth_zh dispatch_ja breadth_ar".split()
prompts = []
for key in keys:
    ids = list(map(int,(Path(".stream-lab")/key/"ids.txt").read_text().split(",")))
    ref = json.loads(Path(f"bench/m5_stream_{key.split('_')[0]}_ids.json").read_bytes())[key]
    if (hashlib.sha256(struct.pack(f"<{len(ids)}q",*ids)).hexdigest()!=ref
            or not 64<=len(ids)<=192 or not all(0<=i<262144 for i in ids)):
        raise ValueError(key)
    prompts.append("{"+",".join(map(str,ids))+"}")

for arm,new in (("base","secondbase"),("linear","secondlinear")):
    src = Path(f".stream-lab/m5_resident_{arm}.cu").read_text(encoding="utf-8")
    a = src.index("    const std::vector<std::vector<int>> panel = ")
    b = src.index(";",a)
    src = src[:a]+"    const std::vector<std::vector<int>> panel = {"+",".join(prompts)+"}"+src[b:]
    if arm=="linear":
        for tag in ("longest>160","e.bmax=160","limit==160","left<=160"):
            if src.count(tag)!=1:
                raise ValueError(tag)
            src = src.replace(tag,tag.replace("160","192"))
    Path(f".stream-lab/m5_resident_{new}.cu").write_text(src,encoding="utf-8")
