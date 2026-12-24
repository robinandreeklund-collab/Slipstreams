"""CUDA calibration only. One signed gain byte per mixed W2 row in fixed expert order."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_panel import replay, ref, codec


def inputs(store, key, digest):
    ids = list(map(int,(gpu.LAB/key/"ids.txt").read_text().split(",")))
    if hashlib.sha256(np.asarray(ids,dtype="<i8").tobytes()).hexdigest()!=digest:
        raise ValueError("calibration identity")
    model = gpu.Model(store,json.loads((gpu.ROOT/"params.json").read_bytes()))
    model.check = gpu.check
    store.hybrid = False
    try:
        model.forward(ids)
    except gpu.PrefixReady:
        model.state.clear()
    else:
        raise ValueError("missing branch")
    x = model.inputs[2]
    score = torch.sigmoid(x @ model.vec(replay.PRE+".gate.weight").T)
    routes = torch.argsort(score+model.vec(replay.PRE+".router_biases"),descending=True,stable=True)[:,:10]
    weights = score.gather(1,routes)
    weights = weights/weights.sum(-1,keepdim=True)*model.p["moe"]["routed_scale"]
    z = ref.mxfp8_dynamic(model.lin(x,replay.PRE+".routed_expert_down_proj"))
    model.wcache.clear()
    return model,z,routes,weights


def fit(y, target):
    # Regularize toward unity. Use all training activations, no calchat/eval labels.
    y = y.double()
    energy = y.square().sum(0)
    ridge = energy.mean()*.25
    delta = (y*(target.double()-y)).sum(0)/(energy+ridge).clamp_min(1e-20)
    return (1024*delta).round().clamp(-127,127).to(torch.int8)


def run():
    manifest = gpu.load("mixed_calibration")
    plan = gpu.load("reserve_plan")
    digest = hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    if digest!=gpu.load("cuda_direct")["manifest_sha256"]:
        raise ValueError("mixed identity")
    store = gpu.Store(manifest)
    traces = {k:inputs(store,k,h) for k,h in zip(("calibration","calchat"),
              [plan["calibration_ids_sha256"],*plan["additional_calibration_sha256"]],strict=True)}
    errors = {k:{m:torch.zeros_like(x[1]) for m in ("mixed","gain")} for k,x in traces.items()}
    codes = []
    order = sorted(map(int,store.records))
    for e in order:
        gpu.check()
        store.hybrid = False
        original = store.expert(replay.PRE,e)
        store.hybrid = True
        mixed = store.expert(replay.PRE,e)
        model,z,_,_ = traces["calibration"]
        q = fit(codec.forward(model,z,mixed),codec.forward(model,z,original))
        codes.append(q)
        gain = (mixed[0],mixed[1]*(1+q.float()[:,None]/1024))
        for key,(model,z,routes,weights) in traces.items():
            ix,slot = torch.where(routes==e)
            if not len(ix):
                continue
            base = codec.forward(model,z[ix],original)
            for name,w in (("mixed",mixed),("gain",gain)):
                errors[key][name][ix] += (codec.forward(model,z[ix],w)-base)*weights[ix,slot,None]
    packed = torch.stack(codes)
    if packed.shape!=(24,768) or store.used!=set(order):
        raise ValueError("missing expert")
    size = manifest["payload"]["mixed"]+packed.numel()
    if size>32*codec.ROW2*.85:
        raise ValueError("byte budget")
    stats = {k:{m:float(v.double().square().sum()) for m,v in group.items()} for k,group in errors.items()}
    passed = all(row["gain"]<row["mixed"] for row in stats.values())
    blob = packed.cpu().numpy().tobytes()
    sha = hashlib.sha256(blob).hexdigest()
    if passed:
        path = gpu.LAB/(sha+".gain")
        if not path.exists():
            with path.open("xb") as f:
                f.write(blob)
        if path.read_bytes()!=blob:
            raise ValueError("gain cache drift")
    return dict(manifest_sha256=digest,scale=1024,order=order,payload_bytes=size,
                gain_sha256=sha,errors=stats,passed=passed,device=torch.cuda.get_device_name())


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        result = run()
    print(result["errors"],result["passed"],flush=True)
    with Path("bench/m5_stream_cuda_gain.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
