"""Tokenize pinned natural code and documentation excerpts for sparse prefill."""
from pathlib import Path
import hashlib,json,struct,subprocess,sys
from mistral_common.tokens.tokenizers.tekken import Tekkenizer

tk=Tekkenizer.from_file(Path.home()/".cache/inferensmotor/mistral5-nano-release/tekken.json")
header=json.loads(Path("bench/m5_stream_reserve_plan.json").read_bytes())["header"]["tokens"]
assert header[0]==1 and header[-1]==3
revision="f7bc9d687e6d43099dd0a02a9b66609b6f370d7b"
rows=[]
cases=[(2112,"tools/m5_ref.py","Describe the implementation and one limitation in English."),
                        (2305,"README.md","Sammanfatta projektet och en teknisk begränsning på svenska.")]
panel="sparseprobe"
if sys.argv[1:]==["--long"]:
    panel="sparselong"
    cases=[(2499,"tools/check_chat_m5.py","Explain two checks in this code in English."),
           (2560,"engine/mcp.h","Beskriv på svenska hur koden hanterar verktyg och fel.")]
elif sys.argv[1:]==["--edge"]:
    panel="sparseedge"
    cases=[(2052,"engine/chat_m5.h","Describe how this chat template handles special tokens."),
           (2054,"engine/chat_q4.h","Erkläre die wichtigsten Schritte der Eingabeverarbeitung.")]
elif sys.argv[1:]==["--multi"]:
    panel="widemulti"
    cases=[
        (513,"tools/check_q4_slots.py","Beskriv på svenska vad testet mäter och föreslå ett ytterligare testfall."),
        (689,"tools/m5_experts.py","请用中文说明这个工具如何读取数据，列出两个需要验证的假设。"),
        (813,"tools/drafter/dmodel.py","Erkläre die Tensorformen und gib ein konkretes Beispiel auf Deutsch."),
        (1024,"tools/dflash_ref.py","Explique en français le rôle de cette référence et propose un test unitaire."),
        (1219,"tools/drafter/train.py","اشرح بالعربية خطوات التدريب في هذا المقتطف واقترح طريقة للتحقق من النتيجة."),
        (1507,"tools/m5_mtp.py","Explica en español el flujo de datos y señala una limitación del fragmento."),
        (1816,"tools/check_pack_m5.py","検証している項目を日本語で説明し、追加すべきテストを一つ示してください。"),
        (2355,"engine/serve_m5.cu","Summarize how requests are handled in this excerpt. Include one example and identify any missing context.")]
elif sys.argv[1:]:
    raise ValueError("unexpected option")
for n,name,question in cases:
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
    prefix="widemulti" if panel=="widemulti" else "sparseprobe"
    path=Path(f".stream-lab/{prefix}-{n}.txt")
    content=",".join(map(str,ids))
    if path.exists() and path.read_text()!=content:
        raise ValueError("input drift")
    if not path.exists():
        path.write_text(content)
p=Path(f"bench/m5_stream_{panel}_manifest.json")
content=json.dumps(rows,indent=2)+"\n"
if p.exists() and p.read_text()!=content:
    raise ValueError("manifest drift")
if not p.exists():
    p.write_text(content)
