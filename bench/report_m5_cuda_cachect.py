"""Verify buffered CLI cache capacity on actual prompts without resident bonuses."""
import json
from pathlib import Path
import sys


def load(tag):
    return json.loads(Path(f"bench/m5_stream_cuda_{tag}.json").read_bytes())


def eos():
    binary=load("fileread")["binary"]
    logs=set()
    total=peak=0
    for a in load("func16_funcbase")["rows"]:
        key=a["task"]
        b=load("readeoscompact_"+key)
        r=load("cacheeoscompact_"+key)
        if (r["slots"]!=2262 or b["slots"]!=1885 or r["binary"]!=binary or b["binary"]!=binary
                or not r["correct"] or not r["eos"] or not 0<r["peak_mib"]<16384
                or r["input_sha256"]!=b["input_sha256"]
                or any(r[k]!=a[k] or r[k]!=b[k] for k in ("task","generated","choices","output_sha256"))):
            raise ValueError(key)
        logs.add(r["log"])
        peak=max(peak,r["peak_mib"])
        total+=r["generated"]
    if len(logs)!=11:
        raise ValueError("missing EOS launches")
    print("EOS",len(logs),total,"peak",peak)
    return binary


def trials():
    for j,i in enumerate((1,3,4,7)):
        ref=load(f"readctcompact_{i}_{0 if j%2 else 1}")
        if not ref["evidence"]["file_read"]:
            raise ValueError("unexpected reference arm")
        for k in range(4):
            yield f"cachect_{i}_{k}",ref,i,k,(k in (1,2)) ^ bool(j%2)


def verify(row,ref,binary,i,k,balanced,misses,logs):
    slots=2262 if balanced else 1885
    if ((row["binary"],row["slots"],row["index"],row["position"])!=(binary,slots,i,k)
            or ref["binary"]!=binary or not row["side"] or row["log"] in logs
            or not 0<max(t[1] for t in row["telemetry"])<=row["peak_mib"]<16384
            or not 0<row["prefill"]<row["cold"] or not row["decode"]>0
            or any(row[x]!=ref[x] for x in ("task","prompt","choices","output_sha256","n"))
            or row["misses"]!=misses.setdefault((i,slots),row["misses"] if balanced else ref["misses"])):
        raise ValueError((i,k))
    logs.add(row["log"])


def report():
    binary=eos()
    misses,logs={},set()
    arms=[[],[]]
    for tag,ref,i,k,balanced in trials():
        row=load(tag)
        verify(row,ref,binary,i,k,balanced,misses,logs)
        arms[balanced].append(row)
    for arm in arms:
        print(arm[0]["slots"],"peak",max(r["peak_mib"] for r in arm))
    for key in ("prefill","decode","cold","misses"):
        totals=[sum(r[key] for r in arm) for arm in arms]
        vals=[sum(r["n"] for r in arm)/t if key=="decode" else t/len(arm)
              for arm,t in zip(arms,totals)]
        print("decode tok/s" if key=="decode" else key,*map(lambda x:round(x,4),vals),
              round(100*(vals[1]/vals[0]-1),2),"% wins",sum(b[key]<a[key] for a,b in zip(*arms)),"/8")


if __name__=="__main__":
    eos() if "--eos-only" in sys.argv else report()
