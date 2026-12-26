"""Causal expert counts retained across eviction. Decay once per period of idle visits."""
import json
from pathlib import Path
import sys
import torch
from check_m5_cuda_sparsecache import gpu,parse,simulate,load


def run():
    baseline=load("jointreuse")["cases"]
    arms=[(0,0),(0,116)]+[(period,step) for period in (116,232,464,928,1856) for step in (58,116)]
    periods,strengths=torch.tensor(arms,dtype=torch.int32).T.contiguous()
    bonus=torch.zeros(len(arms),29*512,dtype=torch.int32)
    cases={}
    for key,ref in baseline.items():
        gpu.check()
        n,cap=map(int,key.split("_"))
        budget="full" if cap==5974 else "16"
        r=load(f"sparsecli16_{n}_4" if cap==1885 else
               f"sparsefetch{budget}_{n}" if n>2100 else f"fetchrepeat{budget}_{n}_64")
        count=(gpu.LAB/"mtptraces"/r["record"]).stat().st_size//4
        part,_,cut,layers=parse(dict(r,routes=r["digest"],entries=count,prompt=n),record=r["record"])
        if r["digest"]!=ref["digest"] or r["slots"]!=cap:
            raise ValueError("trace mismatch")
        m=simulate([part],[(cap,0,bonus[0,:0])]*len(arms),bonus,activate=cut,mtp=True,
                   reuse=strengths,periods=periods)
        d=m[:,cut:]
        total=d.sum(1).tolist()
        draft=d[:,layers==28].sum(1).tolist()
        if (int(m[0].sum())!=r["misses"] or not (m[:,:cut]==m[:1,:cut]).all() or
                total[:2]!=ref["total"][:2] or draft[:2]!=ref["draft"][:2]):
            raise ValueError("stock or hit control drift")
        cases[key]=dict(digest=r["digest"],total=total,draft=draft)
        print(key,total,flush=True)
    return dict(device=torch.cuda.get_device_name(),period_and_credit=arms,cases=cases)


if __name__=="__main__":
    gpu.owner=sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.06)
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.device("cuda"):
        result=run()
    with Path("bench/m5_stream_cuda_histdecay.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
