"""Compare retention and zero-credit wide eviction to frozen reader routes."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_exacttail import LAB,CASES,capture,verify


def load(tag):
    return json.loads(Path(f"bench/m5_stream_cuda_{tag}.json").read_bytes())


def run(owner,budget=None,*,stock=False):
    exe=LAB/"m5_promptkeep.exe"
    binary=hashlib.sha256(exe.read_bytes()).hexdigest()
    audit=load("fileread")
    if budget and load("promptkeep")["binary"]!=binary:
        raise ValueError("not audited")
    if stock and budget not in ("full","compact"):
        raise ValueError("stock comparison requires a budget")
    series="keepstock" if stock else "promptkeep"
    rows=[]
    misses={}
    for j,i in enumerate(CASES):
        ref=audit["rows"][2*j+1]
        if budget=="compact":
            ref=load(f"cachect_{i}_{0 if j%2 else 1}")
            if ref["slots"]!=2262:
                raise ValueError("unexpected cache")
        order=(False,True) if not budget else ((True,False,False,True) if j%2 else (False,True,True,False))
        if stock:
            order=tuple(not value for value in order)
        for k,retain in enumerate(order):
            candidate=not stock or retain
            current=exe if candidate else LAB/"m5_fileread.exe"
            expected=binary if candidate else audit["binary"]
            if hashlib.sha256(current.read_bytes()).hexdigest()!=expected:
                raise ValueError("binary drift")
            tag=f"{series}{budget or ''}_{i}_{k}"
            path=Path(f"bench/m5_stream_cuda_{tag}.json")
            if path.exists():
                row=load(tag)
            else:
                row=capture(owner,i,True,exe=current,pre_side=True,split=True,retain=retain if candidate else None,
                            timing=budget,balanced=budget=="compact")
                row.update(retain=retain,binary=expected,budget=budget,index=i,position=k)
                if budget:
                    row["telemetry_fields"]=load("readctfull_1_1")["telemetry_fields"]
            keys=["task","prompt","choices","output_sha256"]
            keys+=["n"] if budget=="compact" else ([] if budget else ["entries","digest"])
            if ((row["binary"],row["retain"],row["budget"],row["index"],row["position"])!=(expected,retain,budget,i,k)
                    or any(row[x]!=ref[x] for x in keys)
                    or not 0<row["peak_mib"]<(16384 if budget=="compact" else 29000)
                    or row["misses"]!=misses.setdefault((i,retain),row["misses"] if retain else ref["misses"])):
                raise ValueError(f"unmatched trial {tag}")
            if stock:
                prior=load(f"promptkeep{budget}_{i}_{k^1}")
                if prior["retain"]!=retain or any(row[x]!=prior[x] for x in ("misses","n","output_sha256")):
                    raise ValueError("cache schedule drift")
            rows.append(row)
            print(tag,retain,row["misses"],row["peak_mib"],flush=True)
            if not path.exists():
                with path.open("x") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                    f.write("\n")
                time.sleep(6)
    if not budget:
        verify(owner,rows)
        with Path("bench/m5_stream_cuda_promptkeep.json").open("x") as f:
            json.dump(dict(binary=binary,rows=rows),f,indent=2,allow_nan=False)
            f.write("\n")


if __name__=="__main__":
    run(sys.argv[1])
