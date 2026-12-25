"""Fresh pinned excerpts for an independent test of layer-dependent retention."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
from mistral_common.tokens.tokenizers.tekken import Tekkenizer

revision = "f7bc9d687e6d43099dd0a02a9b66609b6f370d7b"
paths = """ahead_check best_check burst_check burst_pair check_call_types dflash_accept
drafter/collect drafter/docs floatgpu fmt_decode_merge fmt_logits fmt_quality
head_analysis keep_check m5_pairs m5_server_checks""".split()
prior = json.loads(Path("bench/m5_stream_docs_manifest.json").read_bytes())
tk = Tekkenizer.from_file(Path.home()/".cache/inferensmotor/mistral5-nano-release/tekken.json")
header = json.loads(Path("bench/m5_stream_reserve_plan.json").read_bytes())["header"]["tokens"]
prompts,manifest = [],[]
for i,key in enumerate(paths):
    path = f"tools/{key}.py"
    raw = subprocess.check_output(["git","cat-file","blob",revision+":"+path])
    text = raw.decode("utf-8")
    question = ("Explain what this code does and suggest a test in English." if i%2 else
                "Beskriv vad koden gör och föreslå ett test på svenska.")
    def encode(s):
        return tk.encode(s,bos=False,eos=False)
    prefix = header+encode(question+"\n\n"+path+"\n")
    budget = 310+53*i-len(prefix)-1
    body = encode(text)
    if len(body)>budget:
        body = encode(tk.decode(body[:budget]).rpartition("\n")[0])
    ids = prefix+body+[4]
    digest = hashlib.sha256(struct.pack(f"<{len(ids)}q",*ids)).hexdigest()
    if (not 64<=len(ids)<=1280 or min(body)<40 or
            any(r["task"]==path or r["sha256"]==digest for r in prior+manifest)):
        raise ValueError(path)
    prompts.append("{"+",".join(map(str,ids))+"}")
    manifest.append(dict(task=path,language="en" if i%2 else "sv",length=len(ids),sha256=digest))
if len(prompts)!=16:
    raise ValueError("wrong panel size")
data = json.dumps(manifest,indent=2)+"\n"
path = Path("bench/m5_stream_costdoc_manifest.json")
if path.exists() and path.read_text()!=data:
    raise ValueError("input drift")
if not path.exists():
    path.write_text(data)
print([r["length"] for r in manifest])
