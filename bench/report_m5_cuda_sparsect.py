"""Mirrored prefill comparison, matching fresh launches to traced CUDA controls."""
import json
from pathlib import Path
from statistics import median


def load(tag):
    return json.loads(Path(f"bench/m5_stream_cuda_{tag}.json").read_bytes())


def trials():
    panel=json.loads(Path("bench/m5_stream_sparseprobe_manifest.json").read_bytes())
    for item in panel:
        n=item["length"]
        ref={w:load(f"sparseprobe_{n}_{w}") for w in (0,4)}
        for key in ("binary","output_sha256","choices","generated","input_sha256"):
            if ref[0][key]!=ref[4][key]:
                raise ValueError(f"unmatched probe {n} {key}")
        for k,w in enumerate((0,4,4,0,4,0,0,4)):
            yield f"sparsect_{n}_{k}",item,k,w,ref[w]


def check(row,item,k,w,ref,logs):
    slots=ref.get("slots",5974)
    if slots not in (1885,2262,5974) or row.get("slots",5974)!=slots:
        raise ValueError("unmatched capacity")
    limit=16384 if slots in (1885,2262) else 29000
    if (row["position"]!=k or row["width"]!=w or row["log"] in logs or "record" in row
            or any(row[x]!=ref[x] for x in ("width","binary","output_sha256","choices","generated","misses"))
            or any(row[key]!=value or ref[key]!=value for key,value in item.items())
            or not 0<max(t[1] for t in row["telemetry"])<=row["peak_mib"]<limit
            or not 0<row["prefill_s"]<row["cold_s"] or row["decode_s"]<=0):
        raise ValueError((item["length"],k,w))
    if any(row.get(key)!=ref.get(key) for key in ("wide_forks","split_sites","cli","sparse_groups","cap","eos","rounds","verified_words","first64","blocks","depth","amix","grouped")):
        raise ValueError("overlap path mismatch")
    logs.add(row["log"])


def report(schedule=trials):
    data={}
    logs=set()
    for tag,item,k,w,ref in schedule():
        row=load(tag)
        check(row,item,k,w,ref,logs)
        data.setdefault(item["length"],{0:[],4:[]})[w].append(row)
    for n,arms in data.items():
        print(n,"peak",max(r["peak_mib"] for arm in arms.values() for r in arm))
        for key in ("prefill_s","cold_s","decode_s","misses"):
            means=[sum(r[key] for r in arm)/len(arm) for arm in arms.values()]
            effects=[100*(b[key]/a[key]-1) for a,b in zip(*arms.values(),strict=True)]
            print(key,[round(x,4) for x in means],"paired median %",round(median(effects),2),
                  "wins",sum(x<0 for x in effects),"/4",[round(x,2) for x in effects])
            if key=="prefill_s":
                print("prompt tok/s",[round(n/x,2) for x in means])


if __name__=="__main__":
    report()
