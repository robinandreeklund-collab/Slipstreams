"""Natural repository excerpts, normal adaptive MTP, same binary both arms."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import build_m5_stream_maxchunk as balanced

revision = "f7bc9d687e6d43099dd0a02a9b66609b6f370d7b"
paths = """tools/check_tok.py tools/check_chat.py tools/m5_mtp.py tools/dflash_ref.py
engine/MCP.md engine/VISION.md tools/check_chat_m5.py tools/check_pack_m5.py
tools/check_q4_slots.py tools/compare_m5.py tools/compare_q4.py tools/drafter/train.py
tools/drafter/dmodel.py tools/m5_experts.py tools/m5_ref.py README.md""".split()
tk,header = balanced.chunk.tk,balanced.chunk.header
prompts,manifest = [],[]
for i,path in enumerate(paths):
    text = subprocess.check_output(["git","cat-file","blob",revision+":"+path])
    try:
        text = text.decode("utf-8")
    except UnicodeDecodeError:
        print("CP1252",path)
        text = text.decode("cp1252")
    question = ("Sammanfatta utdraget och ange en begränsning på svenska." if i%2 else
                "Summarize this excerpt and explain one limitation in English.")
    prefix = header+tk.encode(question+"\n\n"+path+"\n",bos=False,eos=False)
    budget = 390+58*i-len(prefix)-1
    def encode(s):
        return tk.encode(s,bos=False,eos=False)
    body = encode(text[:budget*10])
    if len(body)>budget:
        end = tk.decode(body[:budget]).rpartition("\n")[0]
        body = encode(end)
    ids = prefix+body+[4]
    if not 64<=len(ids)<=1280 or min(body)<40:
        raise ValueError((path,len(ids)))
    prompts.append("{"+",".join(map(str,ids))+"}")
    manifest.append(dict(task=path,language="sv" if i%2 else "en",length=len(ids),
        sha256=hashlib.sha256(struct.pack(f"<{len(ids)}q",*ids)).hexdigest()))
src = balanced.src
a = src.index("    const std::vector<std::vector<int>> panel = ")
b = src.index(";",a)
src = src[:a]+"    const std::vector<std::vector<int>> panel = {"+",".join(prompts)+"}"+src[b:]
for anchor,new in (("panel[seq%8]","panel[seq]"),("e.spec_fixed!=1","e.spec_fixed!=-1")):
    if src.count(anchor)!=1:
        raise ValueError(anchor)
    src = src.replace(anchor,new)
Path(".stream-lab/m5_resident_docs.cu").write_text(src,encoding="utf-8")
data = json.dumps(manifest,indent=2)+"\n"
path = Path("bench/m5_stream_docs_manifest.json")
if path.exists() and path.read_text()!=data:
    raise ValueError("input drift")
if not path.exists():
    path.write_text(data)
print([r["length"] for r in manifest])
