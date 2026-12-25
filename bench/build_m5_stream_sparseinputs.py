"""Tokenize pinned natural code and documentation excerpts for sparse prefill."""
from pathlib import Path
import hashlib,json,struct,subprocess
from mistral_common.tokens.tokenizers.tekken import Tekkenizer

tk=Tekkenizer.from_file(Path.home()/".cache/inferensmotor/mistral5-nano-release/tekken.json")
header=json.loads(Path("bench/m5_stream_reserve_plan.json").read_bytes())["header"]["tokens"]
assert header[0]==1 and header[-1]==3
revision="f7bc9d687e6d43099dd0a02a9b66609b6f370d7b"
rows=[]
for n,name,question in [(2112,"tools/m5_ref.py","Describe the implementation and one limitation in English."),
                        (2305,"README.md","Sammanfatta projektet och en teknisk begränsning på svenska.")]:
    data=subprocess.check_output(["git","cat-file","blob",revision+":"+name])
    def encode(text):
        return tk.encode(text,bos=False,eos=False)
    ids=header+encode(question+"\n\n"+name+"\n")
    body=encode(data.decode("utf-8"))
    ids+=body[:n-1-len(ids)]+[4]
    if len(ids)!=n or min(body)<40:
        raise ValueError(name)
    digest=hashlib.sha256(struct.pack(f"<{n}q",*ids)).hexdigest()
    rows.append(dict(length=n,source=name,revision=revision,input_sha256=digest))
    path=Path(f".stream-lab/sparseprobe-{n}.txt")
    content=",".join(map(str,ids))
    if path.exists() and path.read_text()!=content:
        raise ValueError("input drift")
    if not path.exists():
        path.write_text(content)
p=Path("bench/m5_stream_sparseprobe_manifest.json")
content=json.dumps(rows,indent=2)+"\n"
if p.exists() and p.read_text()!=content:
    raise ValueError("manifest drift")
if not p.exists():
    p.write_text(content)
