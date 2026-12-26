"""Protect routed experts by normalized routed error, using calibration traces only."""
import hashlib
import json
from pathlib import Path
import sys
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_gain import wide_data
from check_m5_cuda_layerpanel import LayerStore


def run(early=False,moment=False,*,return_errors=False):
    trace = 'cal65' if early else 'calwide'
    layer = gpu.load("cuda_pack65" if early else "cuda_momentpack" if moment else "cuda_layerpack")
    store = LayerStore({"records":layer["experts"]})
    if moment:
        store.folder = "layer67-moment-v1"
    if early:
        store.mixed_prefix = "layers.64"
        store.folder = "layer65-moment-v1"
    model = gpu.Model(store,json.loads((gpu.ROOT/"params.json").read_bytes()))
    z,r,w = wide_data(gpu.load("reserve_plan"),include_headers=True,trace=trace)
    control = torch.zeros(len(z),10,768)
    error = torch.zeros_like(control)
    for e in range(512):
        if e%16==0:
            gpu.check()
        ix,slot = torch.where(r==e)
        if not len(ix):
            continue
        store.hybrid = False
        a = gpu.codec.forward(model,z[ix],store.expert(store.mixed_prefix,e))
        store.hybrid = True
        b = gpu.codec.forward(model,z[ix],store.expert(store.mixed_prefix,e))
        control[ix,slot] = a*w[ix,slot,None]
        error[ix,slot] = (b-a)*w[ix,slot,None]
    energy = control.double().sum(1).square().sum(1).clamp_min(1e-20)
    if return_errors:
        return r,error.double(),energy
    impact = error.double().square().sum(2)/energy[:,None]
    if not torch.isfinite(impact).all():
        raise ValueError("invalid calibration")
    scores = torch.zeros(512,dtype=torch.float64)
    for e in range(512):
        scores[e] = impact[r==e].sum()
    ranked = scores.argsort(descending=True,stable=True)
    keep = ranked[:134 if moment else 132]
    ids = keep.tolist()
    records = {e:v for e,v in layer["experts"].items() if int(e) not in ids}
    payload = len(ids)*gpu.codec.ROW2+sum(v["bytes"] for v in records.values())+64
    if len(records)!=(378 if moment else 380) or payload>.85*layer["row2_bytes"]:
        raise ValueError("invalid byte budget")
    protected = torch.isin(r,keep)
    def loss(x):
        return float((x.double().sum(1).square().sum(1)/energy).mean())
    old = loss(error)
    new = loss(error.masked_fill(protected[:,:,None],0))
    return dict(layer=layer["layer"],keep=ids,bytes=payload,calibration_positions=len(z),
                calls=int(protected.sum()),total_calls=r.numel(),active=len(store.used),
                baseline=old,candidate=new,passed=new<old,scores=scores.tolist(),
                records_sha256=hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest(),
                calibration_sha256=hashlib.sha256(json.dumps(gpu.load("cuda_"+trace),sort_keys=True).encode()).hexdigest())


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        early = sys.argv[2:]==["65"]
        moment = sys.argv[2:]==["moment"]
        result = run(early,moment)
    tag = "protect65" if early else "momentprotect" if moment else "layerprotect"
    print({k:v for k,v in result.items() if k not in ("scores","keep")},flush=True)
    with Path(f"bench/m5_stream_cuda_{tag}.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
