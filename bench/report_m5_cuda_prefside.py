"""Profile sums for the same wide MoE blocks. Uninstrumented ABBA separately."""
import json
from pathlib import Path
import sys


def report(budget):
    if budget not in ("16","full"):
        raise ValueError(budget)
    def read(i):
        return json.loads(Path(f"bench/m5_stream_cuda_prefside{budget}_{i}.json").read_bytes())
    side,dense=read(0),read(1)
    if side["binary"]!=dense["binary"] or not side["side"] or dense["side"]:
        raise ValueError("unmatched profiles")
    if any(x[:5]!=y[:5] for x,y in zip(side["stamps"],dense["stamps"],strict=True)):
        raise ValueError("unmatched batches")
    for run in (dense,side):
        print("side",run["side"],"samples",len(run["stamps"]))
        sums={}
        for _,_,li,p,m,a,b,c,d,e,f,g,h in run["stamps"]:
            group=dict(elapsed=h-a,front=b-a,fetch=d-c,shared=f-e,
                post_shared=h-f,fetch_shared_overlap=max(0,min(d,f)-max(c,e)),fetch_front_overlap=max(0,min(d,b)-max(c,a)),
                products=g-(d if run["side"] else f))
            for k,v in group.items():
                sums[k]=sums.get(k,0)+v
        print("profile ms",{k:round(v/1e6,2) for k,v in sums.items()})
    if not Path(f"bench/m5_stream_cuda_prefside{budget}_5.json").exists():
        print("profile only")
        return
    runs=[read(i) for i in range(2,6)]
    if [r["side"] for r in runs]!=[False,True,True,False] or any(
        r["profile"] or r["binary"]!=side["binary"] for r in runs):
        raise ValueError("unmatched quartet")
    for left,right in ((0,3),(1,2)):
        rows=runs[left]["rows"]+runs[right]["rows"]
        print("side",runs[left]["side"],"mean TTFT ms",1000*sum(r["ttft"] for r in rows)/len(rows),
              "decode",sum(r["generated"]-1 for r in rows)/sum(r["decode"] for r in rows),
              "request",sum(r["generated"] for r in rows)/sum(r["decode"]+r["ttft"] for r in rows))
    for control,test in ((0,1),(3,2)):
        pairs=list(zip(runs[control]["rows"],runs[test]["rows"],strict=True))
        print("TTFT wins",sum(b["ttft"]<a["ttft"] for a,b in pairs),"change pct",
              100*(sum(b["ttft"] for a,b in pairs)/sum(a["ttft"] for a,b in pairs)-1))


if __name__=="__main__":
    report(sys.argv[1])
