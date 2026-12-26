"""Diagnostic 0.50 gate versus stock at 5974 slots. Require all output hashes."""
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from check_m5_cuda_sparsefit16 import EXE,PANEL,load,report
from check_m5_cuda_fetchrepeat16 import PANEL as EDGE

CANDIDATE=Path(".stream-lab/m5_gate50.exe")
HASHES=tuple(hashlib.sha256(p.read_bytes()).hexdigest() for p in (EXE,CANDIDATE))


def controls(item,owner=None):
    n=item["length"]
    ref=load(f"sparsefetchfull_{n}" if n>2100 else f"fetchrepeatfull_{n}_64")
    tag=f"gate50_{n}"
    path=Path(f"bench/m5_stream_cuda_{tag}.json")
    if path.exists() or owner is None:
        row=load(tag)
    else:
        from check_m5_cuda_sparsect import capture
        row=capture(owner,item,4,True,exe=CANDIDATE,overlap=True,
                    cli=True,cap=256,blocks=64,draft_log=True)
        row["binary"]=HASHES[1]
        s=(Path(".stream-lab/mtptraces")/row["log"]).read_text(errors="replace")
        matches=re.findall(r"spec round at (\d+): mtp ([01]) drafts \([^)]*\), ([01]) stood, conf ([\d.]+) [\d.]+ [\d.]+, ([\d.]+) ms",s)
        row["gate_log"]=[[int(p),int(d),int(a),float(c),float(t)] for p,d,a,c,t in matches]
    logs=row["gate_log"]
    if (ref["binary"]!=HASHES[0] or row["binary"]!=HASHES[1] or HASHES[0]==HASHES[1]
            or row["slots"]!=5974 or not 0<row["peak_mib"]<29000
            or len(logs)!=row["rounds"] or {line[1] for line in logs}!={0,1}
            or any(a>d or (c<.5 and d) or (c>.5 and not d) for p,d,a,c,t in logs)
            or any(row[k]!=v for k,v in item.items())
            or any(row[k]!=ref[k] for k in ("blocks","generated","split_sites","wide_forks","sparse_groups","eos","cap"))):
        raise ValueError(f"{n} gate control failed {row['log']}")
    if not path.exists():
        with path.open("x") as f:
            json.dump(row,f,indent=2,allow_nan=False)
            f.write("\n")
        time.sleep(6)
    if row["output_sha256"]!=ref["output_sha256"]:
        raise ValueError(f"{n} output drift {row['log']}")
    print(n,ref["rounds"],row["rounds"],ref["misses"],row["misses"],flush=True)
    return [dict(v,overlap=True) for v in (ref,row)]


def schedule():
    for item in PANEL:
        n=item["length"]
        refs=controls(item)
        for k,idx in enumerate((0,1,1,0,1,0,0,1)):
            yield f"gate50time_{n}_{k}",item,k,4,refs[idx]


if __name__=="__main__":
    for item in PANEL+EDGE:
        controls(item,sys.argv[1] if len(sys.argv)>1 else None)
    if len(sys.argv)>1:
        from check_m5_cuda_sparsect import run
        run(sys.argv[1],exe=lambda r: CANDIDATE if r["binary"]==HASHES[1] else EXE,schedule=schedule)
    report(schedule,"binary",HASHES)
