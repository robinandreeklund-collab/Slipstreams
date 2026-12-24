"""Separate direct projection drift from mixed codec error on real routed inputs."""
import ctypes
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from check_m5_cuda_mixed import guard,device_input,codec
from check_m5_cuda_experts import contrast
from check_m5_mixed import audit,load
from m5_stream_records import read
import m5_ref as ref
import m5_stream_suffix as replay


def project(fn,data,x,rows):
    a = x.contiguous().numpy()
    if a.ndim!=2 or a.dtype!=np.float32 or not np.isfinite(a).all():
        raise ValueError("invalid input")
    y = np.empty((len(x),rows),np.float32)
    for src,dst in zip(a,y,strict=True):
        rc = fn(data,len(data),src.ctypes.data,src.size,dst.ctypes.data,dst.size)
        if rc:
            raise RuntimeError(f"CUDA projection failed {rc}")
    return torch.from_numpy(y)


def compare(model,x,original,mixed,apply):
    w1,w2 = mixed
    pre = x@w1.T
    direct = apply(x,len(w1))
    h = ref.mxfp8_dynamic(model.relu2(pre))
    h2 = ref.mxfp8_dynamic(model.relu2(direct))
    dense = h@w2.T
    isolated = apply(h,len(w2))
    equal = torch.equal(h,h2)
    chained = isolated if equal else apply(h2,len(w2))
    controlled = dense if equal else h2@w2.T
    baseline = codec.forward(model,x,original)
    rows = {name:contrast(a,b) for name,a,b in (
        ("w1",pre,direct),("w2",dense,isolated),("hidden",h,h2),
        ("w2_direct_input",controlled,chained),("activation_effect",dense,controlled),
        ("chained",dense,chained),("cpu_codec",baseline,dense),
        ("direct_codec",baseline,chained))}
    for key in ("w1","w2","w2_direct_input"):
        if rows[key]["sse"]>rows[key]["energy"]*1e-10:
            raise ValueError("projection relative L2 over 1e-5")
    return rows


@torch.inference_mode()
def run(owner):
    observed = [guard(owner,True)]
    plan = load("reserve_plan")
    manifest = load("mixed_calibration")
    if not audit(manifest,load("sweep_calibration"),plan)["passed"]:
        raise ValueError("mixed calibration failed")
    probe = load("mixed_view")
    if manifest["records"][str(probe["expert"])]["mixed"]["sha256"]!=probe["sha256"]:
        raise ValueError("probe payload changed")
    preflight = load("cuda_gemv")
    for name,digest in preflight["sources"].items():
        if hashlib.sha256((Path("tools")/name).read_bytes()).hexdigest()!=digest:
            raise ValueError("kernel source drift")
    dll = ctypes.CDLL(str(Path(".stream-lab/m5_stream_gemv.dll").resolve()))
    fn = dll.project_mixed
    fn.argtypes = [ctypes.c_void_p,ctypes.c_int]*3
    fn.restype = ctypes.c_int
    torch.set_num_threads(2)
    root = Path.home()/".cache/inferensmotor/mistral5-nano-release"
    model = ref.Model(ref.Store(root),json.loads((root/"params.json").read_bytes()))
    data,stats = {},{}
    for panel in ("fare","dispatch"):
        for key,digest in load(panel+"_ids").items():
            folder = Path(".stream-lab")/("hold_sv" if key=="fare_sv" else key)
            ids = np.asarray(list(map(int,(folder/"ids.txt").read_text().split(","))),dtype="<i8")
            if hashlib.sha256(ids.tobytes()).hexdigest()!=digest:
                raise ValueError("input drift")
            data[key], = replay.prepare(model,folder,ids,prompt_only=True)
            stats[key] = dict(calls=0,comparisons={})
    prior = load("cuda_sweep")
    for e in prior["decoder"]["experts"]:
        observed.append(guard(owner))
        blob = read(manifest["records"][str(e)]["mixed"])
        weights = codec.decode(blob,67,e)
        packed = device_input(blob)
        original = model.s.expert(replay.PRE,e)
        for key,(_,routes,z,_) in data.items():
            ix = torch.where(routes==e)[0]
            if not len(ix):
                continue
            result = compare(model,z[ix],original,weights,lambda x,m:project(fn,packed,x,m))
            stats[key]["calls"] += len(ix)
            for name,metrics in result.items():
                total = stats[key]["comparisons"].setdefault(name,dict(sse=0.,energy=0.,max_abs=0.,changed=0))
                for k,v in metrics.items():
                    total[k] = max(total[k],v) if k=="max_abs" else total[k]+v
    for key,row in stats.items():
        old = prior["cases"][key]
        if (row["calls"]!=old["calls"] or row["comparisons"]["cpu_codec"]["energy"]!=
                old["comparisons"]["cpu_codec"]["energy"]):
            raise ValueError("baseline changed")
    observed.append(guard(owner))
    return dict(cases=stats,max_sampled_device_mib=max(observed),sources=preflight["sources"],
                manifest_sha256=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest())


if __name__=="__main__":
    report = run(sys.argv[1])
    print("verified calls",sum(r["calls"] for r in report["cases"].values()))
    with Path("bench/m5_stream_cuda_direct.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
