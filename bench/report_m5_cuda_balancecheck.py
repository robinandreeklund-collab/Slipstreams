"""Check the second resident panel and summarize both disjoint panels."""
import json
from pathlib import Path
from report_m5_cuda_balanced16 import collect, summarize, verify


def report():
    logs=set()
    arms=[[],[]]
    controls={}
    for i,balanced in enumerate((True,True,False,False,True)):
        scored=i==0
        ref=json.loads(Path(f"bench/m5_stream_cuda_halvescompact_{1 if scored else 3}.json").read_bytes())
        row=json.loads(Path(f"bench/m5_stream_cuda_balancecheck_{i}.json").read_bytes())
        control=controls.setdefault(scored,row) if balanced else ref
        verify(row,ref,control,ref["binary"],True,True,balanced=balanced,panel="halves",scored=scored)
        if row["log"] in logs or row["log"]==ref["log"]:
            raise ValueError("duplicate launch")
        logs.add(row["log"])
        print(i,row["slots"],row["peak_mib"])
        if scored:
            print("matched EOS",len(row["rows"]),sum(x["generated"] for x in row["rows"]))
        else:
            arms[balanced].extend(row["rows"])
    print("second panel")
    summarize(arms)
    prior=collect()
    if len({r["task"] for r in prior[0]+arms[0]})!=32:
        raise ValueError("overlapping or incomplete panels")
    print("pooled")
    summarize([x+y for x,y in zip(prior,arms,strict=True)])


if __name__=="__main__":
    report()
