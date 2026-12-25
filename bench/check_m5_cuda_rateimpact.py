"""CUDA allocation by observed expert output impact at fixed empirical bit budget."""
import hashlib
import json
from pathlib import Path
import sys
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_ratepanel import Store, score, KEYS
from check_m5_cuda_gain import wide_data


def fit(layer):
    store = Store(layer)
    model = gpu.Model(store,json.loads((gpu.ROOT/"params.json").read_bytes()))
    model.check = gpu.check
    z,r,w = wide_data(gpu.load("reserve_plan"),True,"cal65" if layer==65 else "calwide")
    # Four alternatives per expert: both compressed, exact W1, exact W2, both exact.
    original = torch.zeros(len(z),10,768)
    error = torch.zeros(4,len(z),10,768)
    for e in range(512):
        if e%8==0:
            gpu.check()
        ix,slot = torch.where(r==e)
        if not len(ix):
            continue
        store.hybrid = False
        a = store.expert(store.mixed_prefix,e)
        store.hybrid = True
        b = store.expert(store.mixed_prefix,e)
        ref = gpu.codec.forward(model,z[ix],a)
        original[ix,slot] = ref*w[ix,slot,None]
        for j,matrices in enumerate((b,[a[0],b[1]],[b[0],a[1]])):
            y = gpu.codec.forward(model,z[ix],matrices)
            error[j,ix,slot] = (y-ref)*w[ix,slot,None]
    energy = original.double().sum(1).square().sum(1).clamp_min(1e-20)
    impact = error.double().square().sum(3)/energy[None,:,None]
    cost = torch.zeros(512,4,dtype=torch.float64)
    cost.index_add_(0,r.flatten(),impact.flatten(1).T.contiguous())
    price = store.rate_price
    flags = torch.tensor([[0,0],[1,0],[0,1],[1,1]],dtype=torch.float64)
    extra = price@flags.T
    budget = store.target_bits*.835-store.base_bits
    if budget<=0 or price.min() < -1e-5 or not torch.isfinite(cost).all():
        raise ValueError("invalid calibration")
    idx = torch.arange(512)
    lo,hi = torch.zeros((),dtype=torch.float64),torch.ones((),dtype=torch.float64)
    for _ in range(54):
        mid = (lo+hi)/2
        choice = (cost+mid*extra).argmin(1)
        over = extra[idx,choice].sum()>budget
        lo,hi = torch.where(over,mid,lo),torch.where(over,hi,mid)
    choice = (cost+hi*extra).argmin(1)
    saved = 100*(1-(store.base_bits+extra[idx,choice].sum())/store.target_bits)
    if saved<16.5 or saved>16.65 or not (choice!=0).any():
        raise ValueError("unmatched bit budget")
    mask = flags[choice].bool()
    store.table[mask] = store.grid.float().expand(int(mask.sum()),256,16)
    store.sha = hashlib.sha256(store.table.cpu().numpy().tobytes()).hexdigest()
    store.plan = dict(layer=layer,ideal_saved_pct=float(saved),choices=choice.tolist(),
                      counts=torch.bincount(choice,minlength=4).tolist(),
                      baseline=float(cost[:,0].sum()),selected=float(cost[idx,choice].sum()))
    print(layer,float(saved),store.plan["counts"],store.plan["selected"],flush=True)
    store.used.clear()
    store.hybrid = False
    return store


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        early,late = fit(65),fit(67)
        plan = Path("bench/m5_stream_cuda_rateimpact_plan.json")
        data = [early.plan,late.plan]
        if plan.exists():
            if [r["choices"] for r in json.loads(plan.read_bytes())]!=[r["choices"] for r in data]:
                raise ValueError("calibration drift")
        else:
            with plan.open("x") as f:
                json.dump(data,f,allow_nan=False)
                f.write("\n")
        for key in KEYS:
            path = Path("bench/m5_stream_cuda_rateimpact_"+key+".json")
            if path.exists():
                continue
            row = score(key,early,late)
            print(key,row["results"]["both"]["passed"],flush=True)
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
