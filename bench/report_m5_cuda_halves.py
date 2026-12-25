"""ABBA only: real resident CLI timings with and without W2 transfer overlap."""
import json
from pathlib import Path
import sys


def report(budget):
    if budget not in ("full","compact"):
        raise ValueError(budget)
    runs=[]
    for i,enabled in enumerate((False,True,False,True,True,False)):
        row=json.loads(Path(f"bench/m5_stream_cuda_halves{budget}_{i}.json").read_bytes())
        ref=json.loads(Path(f"bench/m5_stream_cuda_prefcheck{budget}_{1 if i<2 else 2}.json").read_bytes())
        if (row["arm"]!="halves" or row["halves"]!=enabled or not row["side"] or row["profile"]
                or row["coverage"]!=ref["coverage"] or row["slots"]!=ref["slots"]
                or (runs and runs[0]["binary"]!=row["binary"])):
            raise ValueError("config mismatch")
        for r,q in zip(row["rows"],ref["rows"],strict=True):
            if any(r[k]!=q[k] for k in q if k not in ("ttft","decode")):
                raise ValueError(f"unmatched task {r['task']}")
        runs.append(row)
    summarize(budget,runs,(2,3,4,5))


def summarize(budget,runs,order):
    print(budget,"peak MiB",max(r["peak_mib"] for r in runs))
    def metrics(rows):
        decode=sum(r["decode"] for r in rows)
        ttft=sum(r["ttft"] for r in rows)
        n=sum(r["generated"] for r in rows)
        return [(n-len(rows))/decode,n/(ttft+decode),ttft/len(rows)]
    a,b,c,d=[runs[i]["rows"] for i in order]
    for x,y in ((a,b),(d,c),(a+d,b+c)):
        u,v=metrics(x),metrics(y)
        print("decode tok/s, overall tok/s, TTFT s", [round(k,3) for k in u],
              "->",[round(k,3) for k in v],"change %",[round(100*(j/i-1),2) for i,j in zip(u,v)],
              "decode wins",sum(j["decode"]<i["decode"] for i,j in zip(x,y,strict=True)),len(x))


if __name__=="__main__":
    report(sys.argv[1])
