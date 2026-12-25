"""CUDA replay with per-layer miss costs from separate document profiles.
Scores are transfer proxies, not projected end-to-end speedups.
"""
import json
from pathlib import Path
import sys
import torch
import check_m5_cuda_panel as gpu
from check_m5_cuda_mtpcache import KEYS, parse, simulate


def rates(profile):
    layers = profile["breakdown"]["by_layer"]
    count = torch.tensor([x["misses"] for x in layers],dtype=torch.float64)
    exposed = torch.tensor([x["exposed"] for x in layers],dtype=torch.float64)
    if len(layers)!=28 or count.min()<=0 or exposed.min()<=0:
        raise ValueError("invalid calibration")
    return exposed/count


def run():
    profiles = gpu.load("cuda_binsdoc")
    prior = gpu.load("cuda_layercredit")
    result = {}
    for budget,cap,scale in (("16",2436,16),("full",5974,32)):
        base = rates(profiles[budget+"_base"])
        validation = rates(profiles[budget+"_combo"])
        relative = base/base.mean()
        shapes = {"uniform":torch.ones_like(base),"sqrt":relative.sqrt(),"linear":relative}
        weights = torch.stack([x.clamp(.25,2.0) for x in shapes.values()])
        scales = (scale*weights).round().long()
        cases = {}
        for key in KEYS:
            gpu.check()
            row = gpu.load("cuda_fixedbase_"+key)
            (ids,sizes),freq,cut,layers = parse(row)
            active = torch.where(freq>0)[0].int()
            groups = torch.bincount(active.long()//512,minlength=28).int()
            offset = int(sizes[:cut].sum())
            part = (torch.cat((active,ids[offset:])),torch.cat((groups,sizes[cut:])))
            values = torch.nn.functional.pad(scales,(0,1)).repeat_interleave(512,dim=1)
            bonus = ((values*freq[None,:]*128)//row["prompt"]).clamp(max=255).int()
            m = simulate([part],[(cap,0,active[:0])]*len(shapes),bonus,activate=1,mtp=True)
            if not (m[:,:28]==groups).all():
                raise ValueError("invalid schedule")
            d = m[:,28:]
            misses = torch.zeros((len(shapes),29),dtype=torch.long)
            misses.scatter_add_(1,layers[None,:].expand_as(d),d.long())
            old = prior["cases"][key]["exact"+budget]
            j = prior["labels"].index("linear_"+str(scale))
            if int(misses[0].sum())!=old["decode"][j] or int(misses[0,-1])!=old["draft"][j]:
                raise ValueError(f"uniform control mismatch {key}")
            trunk = misses[:,:28].double()
            cases[key] = dict(total=misses.sum(1).tolist(),draft=misses[:,-1].tolist(),
                base_proxy_ms=((trunk@base)/1e6).tolist(),
                combo_proxy_ms=((trunk@validation)/1e6).tolist())
            print(budget,key,cases[key]["total"],flush=True)
        result[budget] = dict(labels=list(shapes),scales=scales.tolist(),cases=cases)
    return result


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.device("cuda"):
        result = run()
    with Path("bench/m5_stream_cuda_layercost.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
