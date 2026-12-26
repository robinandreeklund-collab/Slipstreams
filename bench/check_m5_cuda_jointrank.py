"""Calibration-only allocation across 16 independent prompts, fixed aligned byte counts."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_gain import wide_data
from check_m5_cuda_pairpanel import candidate,digest


def extra(f):
    data = gpu.load("cuda_calplus")
    keys = gpu.load("calplus_ids")
    if set(keys)!=set(data["cases"]) or data["device"]!=torch.cuda.get_device_name():
        raise ValueError("unpaired calibration")
    columns = [[],[],[]]
    for k,sha in keys.items():
        row = data["cases"][k]
        if row["input_sha256"]!=sha:
            raise ValueError("input drift")
        for parts,(tag,width,dtype) in zip(columns,(("x",768,"<f4"),("routes",10,"<i8"),("weights",10,"<f4")),strict=True):
            ident = row["cache"][str(f)][tag]
            raw = (gpu.LAB/"calplus"/(ident+".bin")).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=ident:
                raise ValueError("trace drift")
            parts.append(gpu.upload(np.frombuffer(raw,dtype=dtype).reshape(row["positions"],width)))
    return tuple(torch.cat(parts) for parts in columns)


def run(f,*,return_errors=False,distinct=False,return_terms=False):
    pack = gpu.load("cuda_pack65" if f==65 else "cuda_momentpack")
    store = candidate(f)
    store.records = pack["experts"]
    model = gpu.Model(store,json.loads((gpu.ROOT/"params.json").read_bytes()))
    base = wide_data(gpu.load("reserve_plan"),True,"cal65" if f==65 else "calwide")
    z,r,w = [torch.cat((a,b)) for a,b in zip(base,extra(f),strict=True)]
    original = torch.zeros(len(z),10,768)
    error = torch.zeros_like(original)
    if return_terms:
        packed = torch.zeros_like(original)
    for e in range(512):
        if e%8==0:
            gpu.check()
        ix,slot = torch.where(r==e)
        if not len(ix):
            continue
        store.hybrid = False
        a = gpu.codec.forward(model,z[ix],store.expert(store.mixed_prefix,e))
        store.hybrid = True
        b = gpu.codec.forward(model,z[ix],store.expert(store.mixed_prefix,e))
        original[ix,slot] = a*w[ix,slot,None]
        if return_terms:
            packed[ix,slot] = b*w[ix,slot,None]
        error[ix,slot] = (b-a)*w[ix,slot,None]
    if return_terms:
        return model,store.mixed_prefix,z,r,original,packed,error
    energy = original.double().sum(1).square().sum(1).clamp_min(1e-20)
    if return_errors:
        return z,r,error.double(),energy
    impact = error.double().square().sum(2)/energy[:,None]
    if distinct:
        _,idx,counts=torch.unique(z,dim=0,return_inverse=True,return_counts=True)
        impact=impact/counts[idx,None]
    scores = torch.stack([impact[r==i].sum() for i in range(512)])
    if not torch.isfinite(scores).all():
        raise ValueError("nonfinite error")
    count = 140 if f==65 else 134
    keep = scores.argsort(descending=True,stable=True)[:count].tolist()
    prior = gpu.load("cuda_protect65" if f==65 else "cuda_momentprotect")
    prev = sorted(range(512),key=lambda e:-prior["scores"][e])[:count]
    def metrics(experts):
        mask = torch.isin(r,torch.tensor(experts))
        loss = error.double().masked_fill(mask[:,:,None],0).sum(1).square().sum(1)/energy
        return dict(first=float(loss[:len(base[0])].mean()),second=float(loss[len(base[0]):].mean()),
                    total=float(loss.mean()),calls=int(mask.sum()))
    records = {e:v for e,v in pack["experts"].items() if int(e) not in keep}
    budget = 8256+sum((r["bytes"]+63)//64*64 for r in pack["experts"].values())+622080*count
    if budget!=gpu.load("cuda_budgetfiles")[int(f==67)]["bytes"]:
        raise ValueError("budget changed")
    return dict(keep=keep,positions=len(z),active=len(store.used),replaced=len(set(keep)-set(prev)),
                scores=scores.tolist(),bytes=budget,manifest_sha256=digest(records),
                original=metrics(prev),candidate=metrics(keep),layer=f)


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.2)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        result = {f:run(f) for f in (65,67)}
    for f,row in result.items():
        print(f,row["replaced"],row["original"],row["candidate"],flush=True)
    with Path("bench/m5_stream_cuda_jointrank.json").open("x") as file:
        json.dump(result,file,indent=2,allow_nan=False)
        file.write("\n")
