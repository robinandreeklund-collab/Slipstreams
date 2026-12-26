"""Diagnostic 4096-byte W2 correction per compressed expert, fitted only on calwide."""
import hashlib
import json
from pathlib import Path
import sys
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_gain import inputs,wide_data
from check_m5_cuda_pairpanel import candidate,digest


def solve(model,z,mixed,target,regularization=.25):
    # Map a column correction u to (H * u) @ W.T without a 4096-square Gram.
    h = gpu.ref.mxfp8_dynamic(model.relu2(z @ mixed[0].T))
    w = mixed[1]
    residual = target-h@w.T
    rhs = ((residual@w)*h).sum(0)
    diag = h.square().sum(0)*w.square().sum(0)
    ridge = diag.mean()*regularization
    def normal(u):
        return ((((h*u)@w.T)@w)*h).sum(0)+ridge*u
    u = torch.zeros_like(rhs)
    r = rhs
    pre = 1/(diag+ridge).clamp_min(1e-20)
    p = r*pre
    rz = r@p
    for _ in range(4):
        v = normal(p)
        alpha = rz/(p@v).clamp_min(1e-20)
        u = u+alpha*p
        r = r-alpha*v
        s = r*pre
        nxt = r@s
        p = s+(nxt/rz.clamp_min(1e-20))*p
        rz = nxt
    if not u.is_cuda or not torch.isfinite(u).all():
        raise ValueError("invalid correction")
    q = (1024*u).round().clamp(-127,127).to(torch.int8)
    d = q.float()/1024
    # Reject quantized steps which increase the regularized objective.
    benefit = d@(2*rhs-normal(d))
    if not torch.isfinite(benefit):
        raise ValueError("invalid objective")
    return torch.where(benefit>0,q,0)


def run(regularization=.25,*,pre_solver=None):
    store = candidate(67)
    plan = gpu.load("reserve_plan")
    z,_,_ = wide_data(plan,include_headers=True)
    traces = {k:inputs(store,k,h) for k,h in zip(("calibration","calchat"),
              [plan["calibration_ids_sha256"],*plan["additional_calibration_sha256"]],strict=True)}
    errors = {k:{m:torch.zeros_like(x[1]) for m in ("mixed","gain")} for k,x in traces.items()}
    codes = []
    order = sorted(map(int,store.records))
    for e in order:
        gpu.check()
        store.hybrid = False
        original = store.expert(store.mixed_prefix,e)
        store.hybrid = True
        mixed = store.expert(store.mixed_prefix,e)
        model = traces["calibration"][0]
        if pre_solver is None:
            q = solve(model,z,mixed,gpu.codec.forward(model,z,original),regularization)
        else:
            q = pre_solver(model,z,mixed[0],original[0],regularization)
        codes.append(q)
        if pre_solver is None:
            updated = (mixed[0],mixed[1]*(1+q.float()[None,:]/1024))
        else:
            updated = (mixed[0]*(1+q.float()[:,None]/1024),mixed[1])
        for key,(m,x,routes,weights) in traces.items():
            ix,slot = torch.where(routes==e)
            if not len(ix):
                continue
            base = gpu.codec.forward(m,x[ix],original)
            for name,w in (("mixed",mixed),("gain",updated)):
                errors[key][name][ix] += (gpu.codec.forward(m,x[ix],w)-base)*weights[ix,slot,None]
        if len(codes)%50==0:
            print(len(codes),flush=True)
    packed = torch.stack(codes)
    if packed.shape!=(380,4096) or packed.dtype!=torch.int8 or store.used!=set(order):
        raise ValueError("incomplete records")
    buf = packed.cpu().numpy().tobytes()
    size = gpu.load("cuda_layerprotect")["bytes"]+len(buf)
    if size>.85*512*gpu.codec.ROW2:
        raise ValueError("budget")
    sha = hashlib.sha256(buf).hexdigest()
    path = gpu.LAB/(sha+".gain")
    if not path.exists():
        with path.open("xb") as f:
            f.write(buf)
    if path.read_bytes()!=buf:
        raise ValueError("round trip")
    stats = {k:{m:float(v.double().square().sum()) for m,v in group.items()} for k,group in errors.items()}
    return dict(errors=stats,passed=all(r["gain"]<r["mixed"] for r in stats.values()),
                order=order,scale=1024,device=torch.cuda.get_device_name(),bytes=size,
                gain_sha256=sha,manifest_sha256=digest(store.records),
                calibration_sha256=digest(gpu.load("cuda_calwide")),gain_bytes=len(buf),
                nonzero=int(torch.count_nonzero(packed)))


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        result = run()
    print(result["errors"],result["passed"],flush=True)
    with Path("bench/m5_stream_cuda_layergain.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
