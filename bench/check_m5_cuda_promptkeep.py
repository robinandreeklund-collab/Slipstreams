"""Compare retention and zero-credit wide eviction to frozen reader routes."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_exacttail import LAB,CASES,capture,verify


def load(tag):
    return json.loads(Path(f"bench/m5_stream_cuda_{tag}.json").read_bytes())


def run(owner,budget=None):
    exe=LAB/"m5_promptkeep.exe"
    binary=hashlib.sha256(exe.read_bytes()).hexdigest()
    audit=load("fileread")
    if budget and load("promptkeep")["binary"]!=binary:
        raise ValueError("not audited")
    rows=[]
    misses={}
    for j,i in enumerate(CASES):
        ref=audit["rows"][2*j+1]
        if budget=="compact":
            ref=load(f"cachect_{i}_{0 if j%2 else 1}")
            if ref["slots"]!=2262:
                raise ValueError("unexpected cache")
        order=(False,True) if not budget else ((True,False,False,True) if j%2 else (False,True,True,False))
        for k,retain in enumerate(order):
            if hashlib.sha256(exe.read_bytes()).hexdigest()!=binary:
                raise ValueError("binary drift")
            tag=f"promptkeep{budget or ''}_{i}_{k}"
            path=Path(f"bench/m5_stream_cuda_{tag}.json")
            if path.exists():
                row=load(tag)
            else:
                row=capture(owner,i,True,exe=exe,pre_side=True,split=True,retain=retain,
                            timing=budget,balanced=budget=="compact")
                row.update(retain=retain,binary=binary,budget=budget,index=i,position=k)
                if budget:
                    row["telemetry_fields"]=load("readctfull_1_1")["telemetry_fields"]
            keys=["task","prompt","choices","output_sha256"]
            keys+=["n"] if budget=="compact" else ([] if budget else ["entries","digest"])
            if ((row["binary"],row["retain"],row["budget"],row["index"],row["position"])!=(binary,retain,budget,i,k)
                    or any(row[x]!=ref[x] for x in keys)
                    or not 0<row["peak_mib"]<(16384 if budget=="compact" else 29000)
                    or row["misses"]!=misses.setdefault((i,retain),row["misses"] if retain else ref["misses"])):
                raise ValueError(f"unmatched trial {tag}")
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
