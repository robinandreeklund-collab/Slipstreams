"""Compact CUDA replay. Future arms measure opportunity only, never dispatch."""
import json
from pathlib import Path
import sys
import torch
from check_m5_cuda_future import sanity
from check_m5_cuda_sparsecache import gpu,parse,simulate,load


def run():
    sanity()
    cap=2262
    cases={}
    horizons=[0,7,14,29,58,116,232,464,100000]
    strengths=[0,28,58,116,232]
    for n in (2499,2560,2052,2054):
        gpu.check()
        r=load(f"sparsefetch16_{n}" if n>2100 else f"fetchrepeat16_{n}_64")
        count=(gpu.LAB/"mtptraces"/r["record"]).stat().st_size//4
        part,_,cut,layers=parse(dict(r,routes=r["digest"],entries=count,prompt=n),record=r["record"])
        if r["slots"]!=cap or r["generated"]!=256 or (layers!=28).sum()!=28*r["rounds"]:
            raise ValueError("compact control mismatch")
        arms={}
        for name,values in (("reuse",strengths),("horizons",horizons)):
            bonus=torch.zeros(len(values),29*512,dtype=torch.int32)
            m=simulate([part],[(cap,0,bonus[0,:0])]*len(values),bonus,activate=cut,mtp=True,
                       **{name:torch.tensor(values,dtype=torch.int32)})
            if name=="reuse":
                stock=m[0].clone()
            if (not torch.equal(stock,m[0]) or int(stock.sum())!=r["misses"] or
                    not (m[:,:cut]==stock[:cut]).all()):
                raise ValueError("stock replay drift")
            trunk=m[:,cut:][:,layers!=28].sum(1)
            draft=m[:,cut:][:,layers==28].sum(1)
            if n>2100 and int(trunk[0])!=load(f"verifierfit_{n}_0")["ticks"]["misses"]:
                raise ValueError("verifier mismatch")
            arms[name]=dict(trunk=trunk.tolist(),draft=draft.tolist(),total=(trunk+draft).tolist())
            print(n,name,arms[name]["total"],flush=True)
        cases[str(n)]=dict(digest=r["digest"],rounds=r["rounds"],**arms)
    return dict(device=torch.cuda.get_device_name(),slots=cap,cases=cases,
                causal_hit_credit=strengths,offline_only_visit_horizons=horizons)


if __name__=="__main__":
    gpu.owner=sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.06)
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.device("cuda"):
        result=run()
    with Path("bench/m5_stream_cuda_compactreuse.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
