"""Replay observed sparse schedules at fixed cache capacities on CUDA."""
import json
from pathlib import Path
import sys
import torch
import check_m5_cuda_panel as gpu
from check_m5_cuda_mtpcache import parse,simulate
from report_m5_cuda_sparsect import load

CAPS=(1885,2262,4031,5974)


def run(caps=CAPS):
    result={}
    bonus=torch.zeros((len(caps),29*512),dtype=torch.int32)
    policies=[(cap,0,bonus[0,:0]) for cap in caps]
    for n,widths in ((2112,(0,4,8,16,32)),(2305,(0,4,8,16,32)),(2499,(0,4,8))):
        series="sparselong16" if n==2499 else "sparsewide16"
        ref=load(f"{series}_{n}_0")
        for w in widths:
            gpu.check()
            key=f"{series}_{n}_{w}"
            r=load(key)
            if (r["slots"]!=CAPS[0] or r["length"]!=n or r["width"]!=w or
                    any(r[k]!=ref[k] for k in ("input_sha256","output_sha256","choices","binary"))):
                raise ValueError("unmatched controls")
            count=(gpu.LAB/"mtptraces"/r["record"]).stat().st_size//4
            part,_,cut,layers=parse(dict(r,routes=r["digest"],entries=count,prompt=n),record=r["record"])
            m=simulate([part],policies,bonus,activate=cut,mtp=True)
            if int(m[0].sum())!=r["misses"]:
                raise ValueError((key,r["misses"],int(m[0].sum())))
            if n==2112 and caps[-1]==5974 and int(m[-1].sum())!=load(f"sparsewide_{n}_{w}")["misses"]:
                raise ValueError("full capacity mismatch")
            width=w or 1
            if cut!=112+28*((n-2048)//width+(n-2048)%width):
                raise ValueError("dense split")
            row=dict(digest=r["digest"],dense=m[:,:112].sum(1).tolist(),
                     sparse=m[:,112:cut].sum(1).tolist(),decode=m[:,cut:].sum(1).tolist(),
                     draft=m[:,cut:][:,layers==28].sum(1).tolist())
            result[key]=row
            print(key,row["sparse"],row["decode"],flush=True)
    return dict(device=torch.cuda.get_device_name(),capacities=caps,cases=result)


if __name__=="__main__":
    gpu.owner=sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.06)
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.device("cuda"):
        result=run()
    with Path("bench/m5_stream_cuda_sparsecache.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
