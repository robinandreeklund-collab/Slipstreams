"""CUDA three-rate per projection allocation on 16 calibration prompts."""
import hashlib
import json
from pathlib import Path
import sys
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_ratepanel import Store, score, KEYS
from check_m5_cuda_gain import wide_data
from check_m5_cuda_jointrank import extra


def fit(layer,target_pct):
    mild = Store(layer)
    cold = Store(layer,penalty=.256)
    model = gpu.Model(mild,json.loads((gpu.ROOT/"params.json").read_bytes()))
    model.check = gpu.check
    base = wide_data(gpu.load("reserve_plan"),True,"cal65" if layer==65 else "calwide")
    z,r,w = [torch.cat((a,b)) for a,b in zip(base,extra(layer),strict=True)]
    original = torch.zeros(len(z),10,768)
    error = torch.zeros(9,len(z),10,dtype=torch.float64)
    mild.hybrid = cold.hybrid = True
    for e in range(512):
        if e%8==0:
            gpu.check()
        ix,slot = torch.where(r==e)
        if not len(ix):
            continue
        mild.hybrid = False
        exact = mild.expert(mild.mixed_prefix,e)
        mild.hybrid = True
        options = [exact,mild.expert(mild.mixed_prefix,e),cold.expert(cold.mixed_prefix,e)]
        ref = gpu.codec.forward(model,z[ix],exact)
        original[ix,slot] = ref*w[ix,slot,None]
        for j in range(1,9):
            y = gpu.codec.forward(model,z[ix],[options[j//3][0],options[j%3][1]])
            error[j,ix,slot] = ((y-ref)*w[ix,slot,None]).double().square().sum(1)
    energy = original.double().sum(1).square().sum(1).clamp_min(1e-20)
    cost = torch.zeros(512,9,dtype=torch.float64)
    cost.index_add_(0,r.flatten(),(error/energy[None,:,None]).flatten(1).T.contiguous())
    # Half a typical single visit of prior mass per expert to avoid zero
    # risk assignments to unseen experts, using calibration observations only.
    cost += .5*cost.sum(0)/r.numel()
    exact_bits = mild.base_bits+mild.rate_price.sum()
    if not torch.allclose(exact_bits,cold.base_bits+cold.rate_price.sum(),rtol=1e-10):
        raise ValueError("unmatched exact rate")
    delta = torch.stack([torch.zeros_like(mild.rate_price),mild.rate_price,cold.rate_price],2)
    gains = (delta[:,0,:,None]+delta[:,1,None,:]).flatten(1)
    need = exact_bits-mild.target_bits*(1-target_pct/100)
    if not torch.isfinite(cost).all() or gains.max(1).values.sum()<need:
        raise ValueError("invalid calibration")
    idx = torch.arange(512)
    lo,hi = torch.zeros((),dtype=torch.float64),torch.ones((),dtype=torch.float64)
    for _ in range(56):
        mid = (lo+hi)/2
        choice = (cost-mid*gains).argmin(1)
        over = gains[idx,choice].sum()<need
        lo,hi = torch.where(over,mid,lo),torch.where(over,hi,mid)
    choice = (cost-hi*gains).argmin(1)
    saved = 100*(1-(exact_bits-gains[idx,choice].sum())/mild.target_bits)
    if saved<target_pct or saved>target_pct+.15:
        raise ValueError("unmatched bit budget")
    flags = torch.stack((choice//3,choice%3),1)
    mild.table[flags==0] = mild.grid.float().expand(int((flags==0).sum()),256,16)
    mild.table[flags==2] = cold.table[flags==2]
    mild.sha = hashlib.sha256(mild.table.cpu().numpy().tobytes()).hexdigest()
    mild.plan = dict(layer=layer,ideal_saved_pct=float(saved),choices=choice.tolist(),
                     counts=torch.bincount(choice,minlength=9).tolist(),
                     baseline=float(cost[:,4].sum()),selected=float(cost[idx,choice].sum()))
    print(layer,float(saved),mild.plan["counts"],mild.plan["selected"],flush=True)
    mild.used.clear()
    mild.hybrid = False
    return mild


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        tag = sys.argv[2] if len(sys.argv)>2 else "ratetier"
        target = {"ratetier":16.5,"ratefloor":10.0,"ratemid":12.5}[tag]
        early,late = fit(65,target),fit(67,target)
        plan = Path("bench/m5_stream_cuda_"+tag+"_plan.json")
        data = [early.plan,late.plan]
        if plan.exists():
            if [r["choices"] for r in json.loads(plan.read_bytes())]!=[r["choices"] for r in data]:
                raise ValueError("calibration drift")
        else:
            with plan.open("x") as f:
                json.dump(data,f,allow_nan=False)
                f.write("\n")
        for key in KEYS:
            path = Path("bench/m5_stream_cuda_"+tag+"_"+key+".json")
            if path.exists():
                continue
            row = score(key,early,late)
            print(key,row["results"]["both"]["passed"],flush=True)
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
