"""Replay observed narrow and stock verifier schedules, with and without cache credit."""
import json
from pathlib import Path
import sys
import torch
from check_m5_cuda_sparsecache import gpu,parse,simulate,load


def analyze(n):
    arms={}
    caps=[2262,5974]
    modes=[(0,0),(0,116),(464,116)]
    periods,strengths=torch.tensor(modes*2,dtype=torch.int32).T.contiguous()
    bonus=torch.zeros(len(periods),29*512,dtype=torch.int32)
    policies=[(cap,0,bonus[0,:0]) for cap in caps for _ in modes]
    compact=load(f"sparsefetch16_{n}" if n>2100 else f"fetchrepeat16_{n}_64")
    for mode in ("draftlog","gate50"):
        gpu.check()
        r=load(f"{mode}_{n}")
        count=(gpu.LAB/"mtptraces"/r["record"]).stat().st_size//4
        part,_,cut,layers,visits,_=parse(dict(r,routes=r["digest"],entries=count,prompt=n),
                                         record=r["record"],schedule=True)
        if mode=="gate50":
            pos,d,accepted,conf,_=torch.tensor(r["gate_log"],dtype=torch.float64).T
        else:
            pos,accepted,conf=torch.tensor(r["draft_log"],dtype=torch.float64).T
            d=torch.ones_like(pos)
        rounds=r["rounds"]
        if (len(pos)!=rounds or pos[0]!=n or not torch.equal(pos.diff(),1+accepted[:-1])
                or rounds+accepted.sum()!=r["verified_words"] or r["output_sha256"]!=compact["output_sha256"]
                or not torch.equal(layers[layers!=28],torch.arange(28).repeat(rounds))
                or not torch.equal(visits.to("cuda")[cut:,2][layers!=28],(10+10*d).repeat_interleave(28))):
            raise ValueError("verifier alignment")
        m=simulate([part],policies,bonus,activate=cut,mtp=True,reuse=strengths,periods=periods)
        total=m[:,cut:].sum(1).reshape(2,3)
        if int(m[3].sum())!=r["misses"]:
            raise ValueError("full miss drift")
        if mode=="draftlog":
            prior=load("histdecay")
            idx=[list(map(tuple,prior["period_and_credit"])).index(x) for x in modes]
            for i,cap in enumerate(caps):
                ref=prior["cases"][f"{n}_{cap}"]
                if r["digest"]!=ref["digest"] or total[i].tolist()!=[ref["total"][j] for j in idx]:
                    raise ValueError("stock history drift")
            pre=m[:,:cut].clone()
        elif not torch.equal(m[:,:cut],pre):
            raise ValueError("prefill drift")
        arms[mode]=dict(digest=r["digest"],rounds=rounds,narrow=int((d==0).sum()),
                        total=total.tolist(),draft=m[:,cut:][:,layers==28].sum(1).reshape(2,3).tolist())
        print(n,mode,arms[mode]["narrow"],total.tolist(),flush=True)
    return arms


if __name__=="__main__":
    gpu.owner=sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.06)
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.device("cuda"):
        result=dict(device=torch.cuda.get_device_name(),slots=[2262,5974],policies=["stock","hit116","history464"],
                    cases={str(n):analyze(n) for n in (2499,2560,2052,2054)})
    with Path("bench/m5_stream_cuda_gatecost.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
