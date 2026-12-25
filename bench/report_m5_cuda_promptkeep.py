"""Report retention separately from changes to the eviction kernel."""
import json
from pathlib import Path
import sys
from statistics import median


def load(tag):
    return json.loads(Path(f"bench/m5_stream_cuda_{tag}.json").read_bytes())


def report(budget,stock=False):
    series="keepstock" if stock else "promptkeep"
    audit=load("promptkeep")
    previous=load("fileread")
    if len(audit["rows"])!=8 or budget not in ("full","compact","audit"):
        raise ValueError("invalid input")
    arms=[[],[]]
    logs=set()
    misses={}
    for j,i in enumerate((1,3,4,7)):
        ref=previous["rows"][2*j+1]
        for k,r in enumerate(audit["rows"][2*j:2*j+2]):
            if (r["binary"]!=audit["binary"] or r["retain"]!=bool(k)
                    or any(r[x]!=ref[x] for x in ("task","entries","choices","chunks","digest","output_sha256"))
                    or (not k and r["misses"]!=ref["misses"])):
                raise ValueError("route drift")
        if budget=="audit":
            continue
        if budget=="compact":
            ref=load(f"cachect_{i}_{0 if j%2 else 1}")
            if ref["slots"]!=2262:
                raise ValueError("unexpected budget")
        for k in range(4):
            keep=(k in (1,2)) ^ bool(j%2) ^ stock
            binary=previous["binary"] if stock and not keep else audit["binary"]
            r=load(f"{series}{budget}_{i}_{k}")
            if ((r["binary"],r["budget"],r["index"],r["position"],r["retain"])!=(binary,budget,i,k,keep)
                    or any(r[x]!=ref[x] for x in ("task","prompt","choices","output_sha256"))
                    or not 0<max(t[1] for t in r["telemetry"])<=r["peak_mib"]<(16384 if budget=="compact" else 29000)
                    or r["log"] in logs or not 0<r["prefill"]<r["cold"] or not r["decode"]>0
                    or r["misses"]!=misses.setdefault((i,keep),r["misses"] if keep else ref["misses"])):
                raise ValueError((i,k))
            if stock:
                prior=load(f"promptkeep{budget}_{i}_{k^1}")
                if prior["retain"]!=keep or any(r[x]!=prior[x] for x in ("misses","n","output_sha256")):
                    raise ValueError("cache schedule drift")
            logs.add(r["log"])
            r["prompt_plus_decode"]=r["prefill"]+r["decode"]
            arms[keep].append(r)
    print("ordered choices per arm",sum(r["choices"] for r in audit["rows"][::2]),
          "audit peak",max(r["peak_mib"] for r in audit["rows"]))
    if budget=="audit":
        return
    print(budget,"peak",max(r["peak_mib"] for arm in arms for r in arm))
    for a,b in zip(*arms,strict=True):
        if a["n"]!=b["n"] or a["task"]!=b["task"]:
            raise ValueError("unmatched pair")
    # Retain anomalous pairs and show sensitivity to any single pair.
    pairs=list(zip(*arms,strict=True))
    effects=[100*(a["decode"]/b["decode"]-1) for a,b in pairs]
    loo=[100*(sum(a["decode"] for j,(a,b) in enumerate(pairs) if j!=i)/
              sum(b["decode"] for j,(a,b) in enumerate(pairs) if j!=i)-1)
         for i in range(len(pairs))]
    print("decode paired median %",round(median(effects),2),"leave-one-out range %",
          round(min(loo),2),round(max(loo),2),"paired %",[round(x,2) for x in effects])
    for key in ("prefill","decode","misses","prompt_plus_decode"):
        totals=[sum(r[key] for r in arm) for arm in arms]
        vals=[sum(r["n"] for r in arm)/t if key=="decode" else t/len(arm)
              for arm,t in zip(arms,totals)]
        print(key,[round(v,4) for v in vals],round(100*(vals[1]/vals[0]-1),2),
              "% wins",sum(b[key]<a[key] for a,b in zip(*arms)),"/8")


if __name__=="__main__":
    report(sys.argv[1],"--stock" in sys.argv[2:])
