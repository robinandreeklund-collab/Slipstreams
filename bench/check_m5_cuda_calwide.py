"""Freeze additional calibration-only CUDA activations for eight unrelated prompts."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_gain import inputs


def run(layer=67):
    manifest = gpu.load("mixed_calibration")
    store = gpu.Store(manifest)
    keys = gpu.load("calwide_ids")
    plan = gpu.load("reserve_plan")
    excluded = {plan["calibration_ids_sha256"],*plan["additional_calibration_sha256"]}
    for panel in ("fare","dispatch","transfer","breadth","confirm"):
        excluded.update(gpu.load(panel+"_ids").values())
    if set(keys.values()) & excluded or len(set(keys.values()))!=8:
        raise ValueError("calibration overlap")
    rows = {}
    folder = gpu.LAB/("calwide" if layer==67 else "cal65")
    folder.mkdir(exist_ok=True)
    for key,digest in keys.items():
        gpu.check()
        model,z,r,w = inputs(store,key,digest,layer)
        if not (z.is_cuda and z.shape==(len(r),768) and r.shape==w.shape==(len(z),10)
                and torch.isfinite(z).all() and torch.isfinite(w).all()
                and (r>=0).all() and (r<512).all()
                and (r.sort(1).values.diff(dim=1)>0).all()):
            raise ValueError("invalid calibration trace")
        cache = {}
        for tag,x in (("x",z),("routes",r),("weights",w)):
            buf = x.contiguous().cpu().numpy().tobytes()
            sha = hashlib.sha256(buf).hexdigest()
            path = folder/(sha+".bin")
            if not path.exists():
                with path.open("xb") as f:
                    f.write(buf)
            if path.read_bytes()!=buf:
                raise ValueError("trace cache drift")
            cache[tag] = sha
        counts = torch.bincount(r.flatten(),minlength=512)
        rows[key] = dict(input_sha256=digest,positions=len(z),cache=cache,
                         calls={e:int(counts[int(e)]) for e in store.records})
        print(key,len(z),sum(rows[key]["calls"].values()),flush=True)
        del model
    return dict(device=torch.cuda.get_device_name(),cases=rows)


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        early = sys.argv[2:]==["65"]
        result = run(65 if early else 67)
    tag = "cal65" if early else "calwide"
    with Path(f"bench/m5_stream_cuda_{tag}.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
