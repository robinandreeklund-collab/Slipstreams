"""Compare four preselected natural documents at 256 tokens and equal capacity."""
import json
from pathlib import Path
import sys
from statistics import median
from report_m5_cuda_promptkeep import load
from report_m5_cuda_keepeos import report as eos


def trials(budget):
    if budget not in ("compact","full"):
        raise ValueError(budget)
    for j,i in enumerate((0,5,10,15)):
        for k in range(4):
            keep=(k in (1,2)) ^ bool(j%2)
            yield f"keeplong{budget}_{i}_{k}",i,k,keep


def check(r,i,k,keep,budget,misses,logs):
    binary=load("promptkeep" if keep else "fileread")["binary"]
    ref=load("halfdocscompact_0")["rows"][i]
    if ((r["binary"],r["index"],r["position"],r["retain"],r["budget"])!=(binary,i,k,keep,budget)
            or not r["side"] or r["log"] in logs or r["n"]!=255
            or not 0<r["prefill"]<r["cold"] or not r["decode"]>0
            or r["prompt"]*280!=ref["prompt_choices"]
            or not 0<max(t[1] for t in r["telemetry"])<=r["peak_mib"]<(16384 if budget=="compact" else 29000)
            or any(r[x]!=ref[x] for x in ("task","choices","output_sha256"))
            or r["misses"]!=misses.setdefault((i,keep),r["misses"])):
        raise ValueError((budget,i,k))
    logs.add(r["log"])


def report(budget):
    eos(budget)
    arms=[[],[]]
    misses,logs={},set()
    for tag,i,k,keep in trials(budget):
        r=load(tag)
        check(r,i,k,keep,budget,misses,logs)
        r["prompt_plus_decode"]=r["prefill"]+r["decode"]
        arms[keep].append(r)
    print("peak",max(r["peak_mib"] for arm in arms for r in arm))
    for key in ("prefill","decode","prompt_plus_decode","misses"):
        totals=[sum(r[key] for r in arm) for arm in arms]
        vals=[2040/t if key=="decode" else t/8 for t in totals]
        effects=[100*((a[key]/b[key] if key=="decode" else b[key]/a[key])-1)
                 for a,b in zip(*arms,strict=True)]
        print(key,[round(v,4) for v in vals],"change %",round(100*(vals[1]/vals[0]-1),2),
              "paired median %",round(median(effects),2),"wins",
              sum(b[key]<a[key] for a,b in zip(*arms)),"/8",[round(x,2) for x in effects])


if __name__=="__main__":
    report(sys.argv[1])
