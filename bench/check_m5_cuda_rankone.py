"""Calibration-only rank-one W2 residual. Test emitted bytes against both routed controls."""
import hashlib
import json
from pathlib import Path
import sys
import torch
from check_m5_cuda_layergain import gpu,wide_data,inputs,candidate,digest

def unpack(record):
    q=record[:2048]
    right=torch.stack((q&15,q>>4),dim=1).float().reshape(-1,32)-7
    right*=record[2048:2560].view(torch.float32)[:,None]
    left=record[2560:3328].view(torch.int8).float()*record[3328:].view(torch.float32)
    return right.flatten(),left

def fit(model,z,original,mixed):
    h=gpu.ref.mxfp8_dynamic(model.relu2(z@mixed[0].T))
    diff=original[1]-mixed[1]
    residual=h@diff.T
    # Seed with the largest energy row, then approximate the dominant
    # left singular direction of the activation-weighted weight error.
    v=residual.index_select(0,residual.square().sum(1).argmax().view(1))[0]
    for _ in range(6):
        v=residual.T@(residual@v)
        v=v/v.norm().clamp_min(1e-20)
    right=(diff.T@v).reshape(-1,32)
    scales=right.abs().amax(1).clamp_min(1e-20)/7
    q=(right/scales[:,None]).round().clamp(-7,7).add(7).to(torch.uint8).flatten()
    packed=q[::2]|(q[1::2]<<4)
    # Choose the output direction after quantization using calwide only.
    a=h@((q.float().reshape(-1,32)-7)*scales[:,None]).flatten()
    target=gpu.codec.forward(model,z,original)-h@mixed[1].T
    left=(target.T@a)/a.square().sum().clamp_min(1e-20)
    scale=left.abs().amax().clamp_min(1e-20).reshape(1)/127
    code=(left/scale).round().clamp(-127,127).to(torch.int8)
    record=torch.cat((packed,scales.view(torch.uint8),code.view(torch.uint8),scale.view(torch.uint8)))
    r,l=unpack(record)
    if not record.is_cuda or not torch.isfinite(l).all() or not torch.isfinite(r).all():
        raise ValueError("invalid rank-one record")
    error=target-(h@r)[:,None]*l
    return torch.where(error.square().sum()<target.square().sum(),record,0)

def run(solver=fit,fold=False):
    store=candidate(67)
    plan=gpu.load("reserve_plan")
    z,_,_=wide_data(plan,include_headers=True)
    traces={k:inputs(store,k,h) for k,h in zip(("calibration","calchat"),
            [plan["calibration_ids_sha256"],*plan["additional_calibration_sha256"]],strict=True)}
    errors={k:{m:torch.zeros_like(x[1]) for m in ("mixed","rank")} for k,x in traces.items()}
    codes=[]
    order=sorted(map(int,store.records))
    for e in order:
        gpu.check()
        store.hybrid=False
        original=store.expert(store.mixed_prefix,e)
        store.hybrid=True
        mixed=store.expert(store.mixed_prefix,e)
        record=solver(traces["calibration"][0],z,original,mixed)
        codes.append(record)
        right,left=unpack(record)
        for key,(model,x,routes,weights) in traces.items():
            ix,slot=torch.where(routes==e)
            if not len(ix):
                continue
            base=gpu.codec.forward(model,x[ix],original)
            h=gpu.ref.mxfp8_dynamic(model.relu2(x[ix]@mixed[0].T))
            y=h@mixed[1].T
            corrected=h@(mixed[1]+left[:,None]*right[None,:]).T if fold else y+(h@right)[:,None]*left
            for name,value in (("mixed",y),("rank",corrected)):
                errors[key][name][ix]+=(value-base)*weights[ix,slot,None]
        if len(codes)%50==0:
            print(len(codes),flush=True)
    packed=torch.stack(codes)
    if packed.shape!=(380,3332) or packed.dtype!=torch.uint8 or store.used!=set(order):
        raise ValueError("incomplete records")
    buf=packed.cpu().numpy().tobytes()
    size=gpu.load("cuda_layerprotect")["bytes"]+len(buf)
    if size>.85*512*gpu.codec.ROW2:
        raise ValueError("budget")
    sha=hashlib.sha256(buf).hexdigest()
    path=gpu.LAB/(sha+".rank")
    if not path.exists():
        with path.open("xb") as f:
            f.write(buf)
    if path.read_bytes()!=buf:
        raise ValueError("round trip")
    stats={k:{m:float(v.double().square().sum()) for m,v in group.items()} for k,group in errors.items()}
    ref=gpu.load("cuda_layergain")
    if any(abs(v["mixed"]-ref["errors"][k]["mixed"])>1e-5 for k,v in stats.items()):
        raise ValueError("routed baseline drift")
    return dict(errors=stats,passed=all(r["rank"]<r["mixed"] for r in stats.values()),
                order=order,device=torch.cuda.get_device_name(),bytes=size,rank_sha256=sha,
                manifest_sha256=digest(store.records),calibration_sha256=digest(gpu.load("cuda_calwide")),
                rank_bytes=len(buf),active=int(packed.any(1).sum()))

if __name__=="__main__":
    gpu.owner=sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    with torch.inference_mode(),torch.device("cuda"):
        result=run()
    print(result["errors"],result["passed"],flush=True)
    with Path("bench/m5_stream_cuda_rankone.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
