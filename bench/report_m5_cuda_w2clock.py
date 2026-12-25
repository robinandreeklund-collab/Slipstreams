"""Read diagnostic timestamps. These are instrumented stages, never request speed."""
import json
from pathlib import Path
import sys


def load(budget,arm):
    return json.loads(Path(f"bench/m5_stream_cuda_w2clock{budget}_{arm}.json").read_bytes())


def compare(budget):
    if budget not in ("16","full"):
        raise ValueError(budget)
    a,b=[load(budget,k) for k in ("dense","partial")]
    if a["partial"] or not b["partial"] or a["binary"]!=b["binary"] or a["fields"]!=b["fields"]:
        raise ValueError("unmatched profile")
    for li in ("2","4"):
        for start,end in ((0,1),(1,3),(3,21),(0,21)):
            arm=[]
            for row in (a,b):
                bins=row["bins"][li][start:end]
                totals=list(map(sum,zip(*bins,strict=True)))
                if not totals[0]:
                    continue
                q=dict(zip(row["fields"],totals,strict=True))
                q["routed"]=sum(q[k] for k in ("fetch","first","patch","second","tail"))
                q["joint"]=q["shared"]+q["late"]
                arm.append(q)
            if not arm:
                continue
            if len(arm)!=2 or arm[0]["rounds"]!=arm[1]["rounds"]:
                raise ValueError("unmatched visit counts")
            n=arm[0]["rounds"]
            print(li,start,end-1,n,"delta us/visit",{
                k:round((arm[1][k]-arm[0][k])/(1000*n),3)
                for k in arm[0] if k!="rounds"})
            if start==0 and end==21:
                for q in arm:
                    print("total ms",{k:round(v/1e6,2) for k,v in q.items() if k!="rounds"})


if __name__=="__main__":
    compare(sys.argv[1])
