"""Functional panel. Use original IDs and compare complete replies through EOS."""
from pathlib import Path
import hashlib
import json
import struct
import build_m5_stream_linear

keys = ["code","tool","sv",*json.loads(Path("bench/m5_stream_transfer_ids.json").read_bytes())]
if len(keys)!=11:
    raise ValueError(keys)
prompts = []
for key in keys:
    folder = key if key.startswith("transfer_") else "hold_"+key
    ids = list(map(int,(Path(".stream-lab")/folder/"ids.txt").read_text().split(",")))
    ref = json.loads(Path(f"bench/m5_stream_cuda_answer_{key}.json").read_bytes())["input_sha256"]
    if (hashlib.sha256(struct.pack(f"<{len(ids)}q",*ids)).hexdigest()!=ref
            or not 48<=len(ids)<=128 or not all(0<=i<262144 for i in ids)):
        raise ValueError(key)
    prompts.append("{"+",".join(map(str,ids))+"}")

for arm,new in (("base","funcbase"),("linear","funclinear")):
    src = Path(f".stream-lab/m5_resident_{arm}.cu").read_text(encoding="utf-8")
    a = src.index("    const std::vector<std::vector<int>> panel = ")
    b = src.index(";",a)
    src = src[:a]+"    const std::vector<std::vector<int>> panel = {"+",".join(prompts)+"}"+src[b:]
    edits = {"greedy!=96":"greedy!=256","greedy=96;":"greedy=256;",
             "seq<16;":"seq<11;","panel[seq%8]":"panel[seq]"}
    if arm=="linear":
        edits.update({"N>=64*mEK":"N>=48*mEK","left>=64 && left<=160":"left>=48 && left<=160",
                      "if (visual && visual_tail && (P & (P-1))) guse = false;":
                      "if ((visual || P>=48) && (P & (P-1))) guse = false;"})
    for old,replacement in edits.items():
        if src.count(old)!=1:
            raise ValueError(old)
        src = src.replace(old,replacement)
    Path(f".stream-lab/m5_resident_{new}.cu").write_text(src,encoding="utf-8")
