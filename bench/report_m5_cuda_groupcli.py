"""Audit saved M5 grouped timings without requiring the local binary or model."""
import argparse
from pathlib import Path
from statistics import median
from report_m5_cuda_sparsect import check, load
from check_m5_cuda_sparsefit16 import PANEL
from check_m5_cuda_fetchrepeat16 import PANEL as EDGE


def summarize(rows):
    if not rows or len(rows)%2:
        raise ValueError("unpaired timings")
    pairs=[]
    for i in range(0,len(rows),2):
        a,b=sorted(rows[i:i+2],key=lambda x:x["amix"],reverse=True)
        if a["length"]!=b["length"] or (a["amix"],b["amix"])!=(8192,4096):
            raise ValueError("invalid pair")
        pairs.append((a,b))
    for label,arm in zip(("masked","grouped"),zip(*pairs),strict=True):
        print(label,"read",round(sum(r["length"] for r in arm)/sum(r["prefill_s"] for r in arm),2),
              "decode",round(sum(r["generated"]-1 for r in arm)/sum(r["decode_s"] for r in arm),2),
              "median cold TTFT s",round(median(r["cold_s"] for r in arm),4),
              "peak MiB",max(r["peak_mib"] for r in arm))
    for key in ("prefill_s","cold_s","decode_s","total_s"):
        print(key,"wins",sum(b[key]<a[key] for a,b in pairs),"of",len(pairs),
              "paired median delta ms",round(1000*median(b[key]-a[key] for a,b in pairs),2))


def audit(budget,partial):
    logs=set()
    rows=[]
    binary=None
    for item in PANEL+EDGE:
        n=item["length"]
        base=load(f"sparsefetch{budget}_{n}" if n>2100 else f"fetchrepeat{budget}_{n}_64")
        ref=[load(f"groupcli{budget}_{n}_{i}") for i in (0,1)]
        for idx,r in enumerate(ref):
            binary=binary or r["binary"]
            if (r["binary"]!=binary or r["amix"]!=(8192,4096)[idx] or r.get("grouped",False)!=bool(idx)
                    or r["slots"]!=(5974 if budget=="full" else 2262) or r["log"] in logs
                    or any(r[k]!=v for k,v in item.items()) or any(r[k]!=base[k] for k in (
                        "digest","choices","rounds","misses","output_sha256","generated","blocks","slots"))):
                raise ValueError("control drift")
            logs.add(r["log"])
        batch=[]
        for k,idx in enumerate((1,0,0,1,0,1,1,0)):
            tag=f"groupclitime{budget}_{n}_{k}"
            if partial and not Path(f"bench/m5_stream_cuda_{tag}.json").exists():
                continue
            row=load(tag)
            check(row,item,k,4,ref[idx],logs)
            row["total_s"]=row["cold_s"]+row["decode_s"]
            batch.append(row)
        print(n,len(batch),"of 8")
        if len(batch)==8:
            summarize(batch)
            rows.extend(batch)
    if len(rows)==32:
        print("all four prompts")
        summarize(rows)
    elif not partial:
        raise ValueError("missing timings")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--budget",choices=("16","full"),default="full")
    parser.add_argument("--partial",action="store_true")
    args=parser.parse_args()
    audit(args.budget,args.partial)
