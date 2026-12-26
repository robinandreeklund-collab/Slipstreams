"""Reduced-rank ridge fit to the combined W1 and W2 residual. Training activations only."""
import json
from pathlib import Path
import sys
import torch
from check_m5_cuda_rankone import gpu,run,unpack

def solve(model,z,original,mixed):
    h=gpu.ref.mxfp8_dynamic(model.relu2(z@mixed[0].T))
    target=gpu.codec.forward(model,z,original)
    residual=target-h@mixed[1].T
    # Power iterations in output space, then a ridge solve for the
    # projection of the hidden activations onto that residual direction.
    v=residual.index_select(0,residual.square().sum(1).argmax().view(1))[0]
    for _ in range(6):
        v=residual.T@(residual@v)
        v=v/v.norm().clamp_min(1e-20)
    ridge=h.square().sum(1).mean().clamp_min(1e-12)
    rhs=h.T@(residual@v)
    right=torch.zeros_like(rhs)
    r=rhs
    p=r
    rr=r@r
    for _ in range(12):
        ap=h.T@(h@p)+ridge*p
        alpha=rr/(p@ap).clamp_min(1e-20)
        right=right+alpha*p
        r=r-alpha*ap
        nxt=r@r
        p=r+(nxt/rr.clamp_min(1e-20))*p
        rr=nxt
    right=right.view(-1,32)
    scales=right.abs().amax(1).clamp_min(1e-20)/7
    q=(right/scales[:,None]).round().clamp(-7,7).add(7).to(torch.uint8).flatten()
    packed=q[::2]|(q[1::2]<<4)
    d=((q.float().reshape(-1,32)-7)*scales[:,None]).flatten()
    a=h@d
    left=(residual.T@a)/(a.square().sum()+ridge*(d@d)).clamp_min(1e-20)
    scale=left.abs().amax().clamp_min(1e-20).reshape(1)/127
    code=(left/scale).round().clamp(-127,127).to(torch.int8)
    record=torch.cat((packed,scales.view(torch.uint8),code.view(torch.uint8),scale.view(torch.uint8)))
    r,l=unpack(record)
    error=target-h@(mixed[1]+l[:,None]*r[None,:]).T
    loss=error.square().sum()+ridge*(r@r)*(l@l)
    if not record.is_cuda or not torch.isfinite(loss):
        raise ValueError("invalid ridge correction")
    return torch.where(loss<residual.square().sum(),record,0)

if __name__=="__main__":
    gpu.owner=sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    with torch.inference_mode(),torch.device("cuda"):
        result=run(solve,fold=True)
    print(result["errors"],result["passed"],flush=True)
    with Path("bench/m5_stream_cuda_rankridge.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
