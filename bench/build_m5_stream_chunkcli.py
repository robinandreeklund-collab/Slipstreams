"""Repeated excerpts, timing only. Balanced chunks in generated CLI only. Do not touch the sealed confirm split."""
from pathlib import Path
import hashlib
import json
import struct
import build_m5_stream_resident
from mistral_common.tokens.tokenizers.tekken import Tekkenizer

tk = Tekkenizer.from_file(Path.home()/".cache/inferensmotor/mistral5-nano-release/tekken.json")
header = json.loads(Path("bench/m5_stream_reserve_plan.json").read_bytes())["header"]["tokens"]
assert header[0]==1 and header[-1]==3

keys = "code385 ferry511 routes512 sv513 tools767 code768 ferry1024 sv1280".split()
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
    body = ((ids[1:] + tk.encode(chr(10),bos=False,eos=False))*8)[:width-len(prefix)-1]
    ids = prefix+body+[4]
    if len(ids)!=width or min(body)<40:
        raise ValueError(key)
    print(key,width,hashlib.sha256(struct.pack(f"<{width}q",*ids)).hexdigest())
    prompts.append("{"+",".join(map(str,ids))+"}")

src = Path(".stream-lab/m5_resident_base.cu").read_text(encoding="utf-8")
a = src.index("    const std::vector<std::vector<int>> panel = ")
b = src.index(";",a)
src = src[:a]+"    const std::vector<std::vector<int>> panel = {"+",".join(prompts)+"}"+src[b:]
a = src.index("        if (one_pass && pos == 0")
b = src.index("        // Consume a visual suffix",a)
src = src[:a]+"""        if (one_pass && !visual && limit == 384 && left >= 64 && left <= 1280 &&
            pos + (int)left <= aTOPK && pos + (int)left <= ctx && bsmall <= 64 && etot >= 2*mE) {
            const int passes = ((int)left + limit - 1) / limit;
            return ((int)left + passes - 1) / passes;
        }
"""+src[b:]
Path(".stream-lab/m5_resident_chunk.cu").write_text(src,encoding="utf-8")
