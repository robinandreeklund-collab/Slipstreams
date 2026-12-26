"""Fixed depth-one acceptance logs. Trace runs only, never for timing."""
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from check_m5_cuda_sparsefit16 import EXE,PANEL,load
from check_m5_cuda_fetchrepeat16 import PANEL as EDGE
DIR=Path(".stream-lab/mtptraces")


def collect(item,owner):
    n=item["length"]
    ref=load(f"sparsefetchfull_{n}" if n>2100 else f"fetchrepeatfull_{n}_64")
    compact=load(f"sparsefetch16_{n}" if n>2100 else f"fetchrepeat16_{n}_64")
    tag=f"draftlog_{n}"
    path=Path(f"bench/m5_stream_cuda_{tag}.json")
    if path.exists() or not owner:
        row=load(tag)
    else:
        from check_m5_cuda_sparseprobe import capture
        row=capture(owner,item,4,True,exe=EXE,overlap=True,cli=True,cap=256,blocks=64,draft_log=True)
        row["binary"]=hashlib.sha256(EXE.read_bytes()).hexdigest()
    if (row["misses"]!=ref["misses"] or row["slots"]!=5974 or not 0<row["peak_mib"]<29000
            or any(row[k]!=v for k,v in item.items())
            or any(not row[k]==ref[k]==compact[k] for k in ("blocks","digest","choices","rounds",
                    "generated","output_sha256","verified_words","eos","cap","binary"))):
        raise ValueError("draft trace drift")
    lines=(DIR/row["log"]).read_text(errors="replace")
    matches=re.findall(r"spec round at (\d+): mtp 1 drafts \([^)]*\), ([01]) stood, conf (-?[\d.]+) ",lines)
    if len(matches)!=row["rounds"] or lines.count("spec round at ")!=len(matches):
        raise ValueError(f"{n} round count {len(matches)} vs {row['rounds']}")
    parsed=[[int(pos),int(ok),float(conf)] for pos,ok,conf in matches]
    if path.exists() and row["draft_log"]!=parsed:
        raise ValueError("log changed")
    if not path.exists():
        row["draft_log"]=parsed
        with path.open("x") as f:
            json.dump(row,f,indent=2,allow_nan=False)
            f.write("\n")
        time.sleep(6)
    print(n,len(parsed),parsed[:2],flush=True)


if __name__=="__main__":
    for item in PANEL+EDGE:
        collect(item,sys.argv[1] if len(sys.argv)>1 else None)
