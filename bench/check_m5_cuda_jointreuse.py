"""CUDA replay with a fixed 116 hit increment and optional prompt retention."""
import json
from pathlib import Path
import sys
import torch
from check_m5_cuda_sparsecache import gpu,parse,simulate,load


def run():
    cases={}
    labels=["stock","hit116","log112","log112_hit116","log56_hit116"]
    for n in (2499,2560,2052,2054,2112,2305):
        edge=n in (2112,2305)
        for budget in (["small"] if edge else ["full","16"]):
            gpu.check()
            r=load(f"sparsecli16_{n}_4" if edge else
                   f"sparsefetch{budget}_{n}" if n>2100 else f"fetchrepeat{budget}_{n}_64")
            count=(gpu.LAB/"mtptraces"/r["record"]).stat().st_size//4
            part,freq,cut,layers=parse(dict(r,routes=r["digest"],entries=count,prompt=n),record=r["record"])
            cap=r["slots"]
            if cap!={"small":1885,"16":2262,"full":5974}[budget] or r["generated"]!=(64 if edge else 256):
                raise ValueError("capacity mismatch")
            order=freq[:28*512].argsort(descending=True,stable=True)
            x=torch.log2(1+freq.float()/freq[order[cap*5//6-1]].clamp_min(1))
            credits=torch.stack([(x*g).round().clamp(0,255).int() for g in (0,0,112,112,56)])
            m=simulate([part],[(cap,0,credits[0,:0])]*len(labels),credits,activate=cut,mtp=True,
                       reuse=torch.tensor([0,116,0,116,116],dtype=torch.int32))
            d=m[:,cut:]
            total=d.sum(1).tolist()
            key=f"{n}_{cap}"
            if int(m[0].sum())!=r["misses"] or not (m[:,:cut]==m[:1,:cut]).all():
                raise ValueError("stock drift")
            if not edge:
                smooth=load("smoothcredit")["cases"][key]
                if smooth["digest"]!=r["digest"] or total[2]!=smooth["total"][3]:
                    raise ValueError("prompt drift")
            if cap==2262 and load("compactreuse")["cases"][str(n)]["reuse"]["total"][3]!=total[1]:
                raise ValueError("hit drift")
            cases[key]=dict(digest=r["digest"],total=total,draft=d[:,layers==28].sum(1).tolist())
            print(key,total,flush=True)
    return dict(device=torch.cuda.get_device_name(),labels=labels,cases=cases)


if __name__=="__main__":
    gpu.owner=sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.06)
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.device("cuda"):
        result=run()
    with Path("bench/m5_stream_cuda_jointreuse.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
