"""Wider diagnostic prompts and 255/256/257-token boundaries. Do not touch the sealed confirm split."""
from pathlib import Path
import hashlib
import json
import struct
import build_m5_stream_linear
from mistral_common.tokens.tokenizers.tekken import Tekkenizer

tk = Tekkenizer.from_file(Path.home()/".cache/inferensmotor/mistral5-nano-release/tekken.json")
header = json.loads(Path("bench/m5_stream_reserve_plan.json").read_bytes())["header"]["tokens"]
assert header[0]==1 and header[-1]==3

keys = "code ferry routes sv tools code255 ferry256 sv257".split()
prompts = []
for key in keys:
    root = key.rstrip("0123456789")
    ids = list(map(int,(Path(".stream-lab")/root/"ids.txt").read_text().split(",")))
    ref = json.loads(Path(f"bench/m5_stream_cuda_panel_{root}.json").read_bytes())["input_sha256"]
    if (hashlib.sha256(struct.pack(f"<{len(ids)}q",*ids)).hexdigest()!=ref
            or not 192<=len(ids)<=384 or not all(0<=i<262144 for i in ids)):
        raise ValueError(key)
    # Raw teacher-forced text can legitimately emit EOS immediately.
    # Ask for a summary of the text in a proper chat turn instead.
    instruction = ("Sammanfatta texten i tre meningar.\n\n" if root=="sv" else
                   "Summarize this excerpt in three sentences.\n\n")
    prefix = header+tk.encode(instruction,bos=False,eos=False)
    width = int(key[len(root):]) if key!=root else min(384,len(prefix)+len(ids))
    body = ids[1:width-len(prefix)]
    ids = prefix+body+[4]
    if len(ids)!=width or min(body)<40:
        raise ValueError(key)
    print(key,width,hashlib.sha256(struct.pack(f"<{width}q",*ids)).hexdigest())
    prompts.append("{"+",".join(map(str,ids))+"}")

for arm,new in (("base","widebase"),("linear","widelinear")):
    src = Path(f".stream-lab/m5_resident_{arm}.cu").read_text(encoding="utf-8")
    a = src.index("    const std::vector<std::vector<int>> panel = ")
    b = src.index(";",a)
    src = src[:a]+"    const std::vector<std::vector<int>> panel = {"+",".join(prompts)+"}"+src[b:]
    if arm=="linear":
        for tag in ("longest>160","e.bmax=160","limit==160","left<=160"):
            if src.count(tag)!=1:
                raise ValueError(tag)
            src = src.replace(tag,tag.replace("160","384"))
    Path(f".stream-lab/m5_resident_{new}.cu").write_text(src,encoding="utf-8")
