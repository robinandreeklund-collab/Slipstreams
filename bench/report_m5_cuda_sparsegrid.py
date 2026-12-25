"""Balanced order for four widths on the longer pinned sparse input."""
import json
import sys
from pathlib import Path
from statistics import median
from report_m5_cuda_sparsect import load,check

ORDERS=((4,8,32,16),(8,16,4,32),(16,32,8,4),(32,4,16,8))


def trials(compact=False):
    suffix="16" if compact else ""
    panel=json.loads(Path("bench/m5_stream_sparseprobe_manifest.json").read_bytes())
    item,=[p for p in panel if p["length"]==2305]
    ref={w:load(f"sparsewide{suffix}_2305_{w}") for w in (0,4,8,16,32)}
    for w,r in ref.items():
        if r.get("slots",5974)!=(1885 if compact else 5974) or r["width"]!=w or any(r[k]!=ref[0][k] for k in ("binary","output_sha256","choices","generated","input_sha256")):
            raise ValueError(f"unmatched width {w}")
    for j,order in enumerate(ORDERS):
        for i,w in enumerate(order):
            k=j*4+i
            yield f"sparsegrid{suffix}_{k}",item,k,w,ref[w]


def report(compact=False):
    logs=set()
    arms={w:[] for w in (4,8,16,32)}
    for tag,item,k,w,ref in trials(compact):
        row=load(tag)
        check(row,item,k,w,ref,logs)
        arms[w].append(row)
    for w,arm in arms.items():
        t=[r["prefill_s"] for r in arm]
        change=[100*(r["prefill_s"]/a["prefill_s"]-1) for a,r in zip(arms[4],arm,strict=True)]
        print(w,"prefill",t,"median s",round(median(t),4),"aggregate tok/s",round(2305*len(t)/sum(t),2),
              "paired median vs 4 %",round(median(change),2),"wins",sum(x<0 for x in change),
              "misses",arm[0]["misses"],"peak",max(r["peak_mib"] for r in arm))


if __name__=="__main__":
    report("--compact" in sys.argv[1:])
