"""Combined retention and narrowing. Match actual gate routes and predicted misses."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_sparsefit16 import EXE,PANEL,load,report
from check_m5_cuda_fetchrepeat16 import PANEL as EDGE

CANDIDATE=Path(".stream-lab/m5_gatehit.exe")
HASHES=tuple(hashlib.sha256(p.read_bytes()).hexdigest() for p in (EXE,CANDIDATE))


def controls(item,owner=None,full=False):
    n=item["length"]
    budget="full" if full else "16"
    cap=5974 if full else 2262
    ref=load(f"sparsefetch{budget}_{n}" if n>2100 else f"fetchrepeat{budget}_{n}_64")
    gate=load(f"gate50_{n}")
    replay=load("gatecost")
    case=replay["cases"][str(n)]
    idx=replay["slots"].index(cap)
    expected=ref["misses"]-case["draftlog"]["total"][idx][0]+case["gate50"]["total"][idx][1]
    tag=f"gatehit{budget}_{n}"
    path=Path(f"bench/m5_stream_cuda_{tag}.json")
    if path.exists() or owner is None:
        row=load(tag)
    else:
        from check_m5_cuda_sparsect import capture
        row=capture(owner,item,4,True,exe=CANDIDATE,compact=not full,overlap=True,
                    cli=True,cap=256,balanced=not full,blocks=64)
        row["binary"]=HASHES[1]
    if (ref["binary"]!=HASHES[0] or row["binary"]!=HASHES[1] or HASHES[0]==HASHES[1]
            or row["misses"]!=expected or case["gate50"]["digest"]!=row["digest"]
            or row["output_sha256"]!=ref["output_sha256"] or case["draftlog"]["digest"]!=ref["digest"]
            or row["slots"]!=cap or not 0<row["peak_mib"]<(29000 if full else 16384)
            or any(row[k]!=v for k,v in item.items())
            or any(row[k]!=gate[k] for k in ("blocks","digest","choices","rounds","generated",
                     "output_sha256","verified_words","split_sites","wide_forks","sparse_groups","eos","cap"))):
        raise ValueError(f"{n} combined control {row['misses']} expected {expected} {row['log']}")
    if not path.exists():
        with path.open("x") as f:
            json.dump(row,f,indent=2,allow_nan=False)
            f.write("\n")
        time.sleep(6)
    print(n,ref["misses"],expected,flush=True)
    return [dict(v,overlap=True) for v in (ref,row)]


def schedule():
    for item in PANEL+EDGE:
        n=item["length"]
        refs=controls(item)
        for k,idx in enumerate((0,1,1,0,1,0,0,1)):
            yield f"gatehittime16_{n}_{k}",item,k,4,refs[idx]


if __name__=="__main__":
    if len(sys.argv)>1:
        from check_m5_cuda_sparsect import run
        for item in PANEL+EDGE:
            controls(item,sys.argv[1])
        run(sys.argv[1],exe=lambda r: CANDIDATE if r["binary"]==HASHES[1] else EXE,
            schedule=schedule,compact=True)
    report(schedule,"binary",HASHES)
