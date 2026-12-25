"""Balanced 2x2 diagnostic on the longer of the two frozen inputs."""
import json
from pathlib import Path
from statistics import median
from report_m5_cuda_sparsect import load,check

ARMS=((0,False),(4,False),(0,True),(4,True))
ORDERS=((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1))


def schedule():
    panel=json.loads(Path("bench/m5_stream_sparseprobe_manifest.json").read_bytes())
    item,=[p for p in panel if p["length"]==2305]
    refs=[load(f"sparsefork16_2305_{w}_{int(flag)}") for w,flag in ARMS]
    for (w,flag),ref in zip(ARMS,refs,strict=True):
        if (ref["width"]!=w or ref["overlap"]!=flag or ref["slots"]!=1885 or
                any(ref[k]!=refs[0][k] for k in ("input_sha256","output_sha256","binary","generated","choices"))):
            raise ValueError("unmatched controls")
    for j,order in enumerate(ORDERS):
        for i,arm in enumerate(order):
            k=j*4+i
            yield f"sparseforktime16_{k}",item,k,ARMS[arm][0],refs[arm]


def report():
    logs=set()
    arms={arm:[] for arm in ARMS}
    for tag,item,k,w,ref in schedule():
        row=load(tag)
        check(row,item,k,w,ref,logs)
        arms[w,ref["overlap"]].append(row)
    for arm,rows in arms.items():
        print(arm,"tokens/s",round(2305*len(rows)/sum(r["prefill_s"] for r in rows),2),
              "peak",max(r["peak_mib"] for r in rows))
        for key in ("prefill_s","cold_s","decode_s"):
            print(key,"median s",round(median(r[key] for r in rows),4))
            for control in (ARMS[:2] if arm[1] else ARMS[:1]):
                delta=[100*(r[key]/b[key]-1) for r,b in zip(rows,arms[control],strict=True)]
                print("vs",control,"paired median %",round(median(delta),2),"wins",sum(d<0 for d in delta))


if __name__=="__main__":
    report()
