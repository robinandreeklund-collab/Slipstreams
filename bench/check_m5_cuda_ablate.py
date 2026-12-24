"""Diagnostic only. Restore one active expert at a time under frozen CUDA controls."""
import hashlib
import json
from pathlib import Path
import sys
import torch

import check_m5_cuda_panel as gpu
from report_m5_cuda_panel import KEYS, audit


def run(key, prior):
    ids,digest = gpu.fixture(key)
    model = gpu.Model(gpu.store,json.loads((gpu.ROOT/"params.json").read_bytes()))
    model.check = gpu.check
    gpu.store.hybrid = False
    try:
        model.forward(ids)
    except gpu.PrefixReady:
        model.state.clear()
    else:
        raise ValueError("branch point missing")
    base,r = model.branch(False)
    if torch.bincount(r.flatten(),minlength=512).tolist()!=prior["route_counts"]:
        raise ValueError("routing drift")
    records = gpu.store.records
    rows = {}
    try:
        for e in [None,*prior["active"]]:
            gpu.check()
            gpu.store.used.clear()
            gpu.store.records = {k:v for k,v in records.items() if int(k)!=e}
            state,s = model.branch(True)
            if gpu.store.used!=set(prior["active"])-{e} or not torch.equal(r,s):
                raise ValueError("invalid ablation")
            stats = gpu.score(gpu.store,torch.stack((base,state)),ids)
            if stats["reference_nll"]!=prior["reference_nll"]:
                raise ValueError("reference drift")
            if e is None:
                if any(prior[k]!=v for k,v in stats.items()):
                    raise ValueError("mixed control drift")
                continue
            stats["delta_pp"] = stats["ppl_pct"]-prior["ppl_pct"]
            rows[str(e)] = stats
    finally:
        gpu.store.records = records
    return dict(task=key,input_sha256=digest,manifest_sha256=prior["manifest_sha256"],
                control_ppl_pct=prior["ppl_pct"],restore_one=rows)


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    manifest = gpu.load("mixed_calibration")
    digest = hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    if digest!=gpu.load("cuda_direct")["manifest_sha256"]:
        raise ValueError("manifest drift")
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        gpu.store = gpu.Store(manifest)
        for key in KEYS:
            prior = gpu.load("cuda_panel_"+key)
            audit(key,prior,digest,set(map(int,manifest["records"])))
            path = Path(f"bench/m5_stream_cuda_ablate_{key}.json")
            if prior["passed"] or path.exists():
                continue
            print("diagnosing",key,flush=True)
            result = run(key,prior)
            with path.open("x") as f:
                json.dump(result,f,indent=2,allow_nan=False)
                f.write("\n")
