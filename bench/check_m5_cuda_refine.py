"""Refine discrete codes across 32-value block boundaries, keeping the on-disk budget fixed."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_gain import inputs,wide_data
from check_m5_cuda_layerpack import encode,verify
from check_m5_cuda_pairpanel import candidate,digest
from m5_cuda_moment_fit import calibrator


def optimize(x,target,w,original,books,sel,q,mask,scale):
    # Rank candidate changes by exact one-coordinate decrease in
    # ||XW'-target||^2 + ||(W-W0)D||^2. Accept jointly per output row.
    energy = x.square().sum(0)
    ridge = .5*(energy+energy.mean())
    def evaluate(a):
        err = x@a.T-target
        return err,err.square().sum(0)+((a-original).square()*ridge).sum(1)
    residual,cost = evaluate(w)
    initial = cost
    for count in (16,8,4,2):
        grad = residual.T@x+(w-original)*ridge
        cur = books[sel[:,None],q]
        diag = energy+ridge
        optimum = cur-(grad/diag.clamp_min(1e-20)).reshape(-1,32)/scale
        prop = (optimum[:,:,None]-books[sel,None,:]).abs().argmin(2)
        step = ((books[sel[:,None],prop]-cur)*scale).view_as(w)
        step = torch.where(mask.view(len(w),-1,1).expand(-1,-1,32).reshape_as(w),step,0.)
        gain = -step*(2*grad+step*diag)
        values,ix = gain.topk(count,1)
        change = torch.zeros_like(gain,dtype=torch.bool).scatter_(1,ix,values>0)
        qnext = torch.where(change.view_as(q),prop,q)
        trial = torch.where(change,(books[sel[:,None],qnext]*scale).view_as(w),w)
        trial_residual,trial_cost = evaluate(trial)
        take = trial_cost<cost
        w = torch.where(take[:,None],trial,w)
        q = torch.where(take[:,None],qnext.view_as(w),q.view_as(w)).view_as(q)
        residual = torch.where(take[None,:],trial_residual,residual)
        cost = torch.minimum(cost,trial_cost)
    if not torch.isfinite(cost).all() or (cost>initial).any():
        raise ValueError("refinement objective")
    return q,w


def refiner(model,z):
    def refine(books,sel,q,mask,original,factors):
        def split(x):
            return [a.reshape(shape) for a,shape in zip(x.chunk(2),gpu.codec.SHAPES,strict=True)]
        w1,w2 = split(original*factors)
        m1,m2 = split(torch.where(mask[:,None],books[sel[:,None],q],original)*factors)
        a,b = list(zip(*(x.chunk(2) for x in (sel,q,mask,factors)),strict=True))
        pre = z@w1.T
        q1,r1 = optimize(z,pre,m1,w1,books,*a)
        hidden = gpu.ref.mxfp8_dynamic(model.relu2(z@r1.T))
        target = gpu.ref.mxfp8_dynamic(model.relu2(pre))@w2.T
        q2,_ = optimize(hidden,target,m2,w2,books,*b)
        return torch.cat((q1,q2))
    return refine


def run():
    store = candidate(67)
    plan = gpu.load("reserve_plan")
    z,_,_ = wide_data(plan,include_headers=True)
    traces = {k:inputs(store,k,h) for k,h in zip(("calibration","calchat"),
              [plan["calibration_ids_sha256"],*plan["additional_calibration_sha256"]],strict=True)}
    errors = {k:{m:torch.zeros_like(x[1]) for m in ("mixed","refined")} for k,x in traces.items()}
    fit = calibrator(store)
    refine = refiner(traces["calibration"][0],z)
    folder = gpu.LAB/"layer67-refine-v1"
    folder.mkdir(exist_ok=True)
    rows = {}
    start = time.monotonic()
    for e in sorted(map(int,store.records)):
        gpu.check()
        if shutil.disk_usage(folder).free<10*2**30:
            raise SystemExit(75)
        blob,expected,raw = encode(store,e,fit,refine=refine)
        path = folder/f"{e:03d}.msp1"
        if not path.exists():
            with path.open("xb") as f:
                f.write(blob)
        saved = path.read_bytes()
        if saved!=blob or len(saved)!=store.records[str(e)]["bytes"]:
            raise ValueError("record drift")
        verify(store,e,saved,expected)
        rows[str(e)] = dict(bytes=len(blob),sha256=hashlib.sha256(blob).hexdigest())
        store.hybrid = True
        old = store.expert(store.mixed_prefix,e)
        def weights(t):
            return [x.reshape(shape) for x,shape in zip(t.chunk(2),gpu.codec.SHAPES,strict=True)]
        for key,(model,x,routes,w) in traces.items():
            ix,slot = torch.where(routes==e)
            if not len(ix):
                continue
            base = gpu.codec.forward(model,x[ix],weights(raw))
            for tag,mat in (("mixed",old),("refined",weights(expected))):
                errors[key][tag][ix] += (gpu.codec.forward(model,x[ix],mat)-base)*w[ix,slot,None]
        if len(rows)%40==0:
            print(len(rows),round(time.monotonic()-start,1),flush=True)
    stats = {k:{m:float(v.double().square().sum()) for m,v in group.items()} for k,group in errors.items()}
    prev = gpu.load("cuda_layergain")
    if any(v["mixed"]!=prev["errors"][k]["mixed"] for k,v in stats.items()):
        raise ValueError("unmatched routed control")
    size = 132*gpu.codec.ROW2+64+sum(r["bytes"] for r in rows.values())
    if size!=gpu.load("cuda_layerprotect")["bytes"]:
        raise ValueError("byte mismatch")
    return dict(errors=stats,passed=all(v["refined"]<v["mixed"] for v in stats.values()),
                records=rows,bytes=size,manifest_sha256=digest(rows),original_sha256=digest(store.records),
                device=torch.cuda.get_device_name(),seconds=time.monotonic()-start)


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        result = run()
    print(result["errors"],result["passed"],flush=True)
    with Path("bench/m5_stream_cuda_refine.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
