"""Evaluate the fixed-budget refined candidate only after two calibration checks."""
import json
from pathlib import Path
import sys
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_expand import Expand
from check_m5_cuda_pairpanel import candidate,digest
from report_m5_cuda_panel import KEYS,audit


def prepare(rerank=False):
    store = candidate(67)
    if rerank:
        fit = gpu.load("cuda_momentprotect")
        layer = gpu.load("cuda_momentpack")
        records = {e:r for e,r in layer["experts"].items() if int(e) not in fit["keep"]}
        size = 64+134*gpu.codec.ROW2+sum(r["bytes"] for r in records.values())
        if (len(records)!=378 or not fit["passed"] or size!=fit["bytes"] or size>.85*layer["row2_bytes"]
                or fit["calibration_sha256"]!=layer["calibration_sha256"] or digest(records)!=fit["records_sha256"]):
            raise ValueError("unverified reranking")
    else:
        fit = gpu.load("cuda_refine")
        records = fit["records"]
        if (not fit["passed"] or set(fit["errors"])!={"calibration","calchat"}
                or not all(0<=v["refined"]<v["mixed"] for v in fit["errors"].values())
                or fit["device"]!=torch.cuda.get_device_name() or fit["original_sha256"]!=digest(store.records)
                or digest(records)!=fit["manifest_sha256"] or set(records)!=set(store.records)
                or any(r["bytes"]!=store.records[e]["bytes"] for e,r in records.items())
                or fit["bytes"]!=gpu.load("cuda_layerprotect")["bytes"]):
            raise ValueError("unverified refinement")
        store.folder = "layer67-refine-v1"
    store.records = records
    direct = Expand(store)
    baseline = store.expert
    store.hybrid = True
    for e in sorted(map(int,records)):
        gpu.check()
        a = baseline(store.mixed_prefix,e)
        b = direct.expert(store.mixed_prefix,e)
        if not all(torch.equal(x.view(torch.int32),y.view(torch.int32)) for x,y in zip(a,b,strict=True)):
            raise ValueError("decoder drift")
    def select(prefix,e):
        if store.hybrid and prefix==store.mixed_prefix and str(e) in records:
            return direct.expert(prefix,e)
        return baseline(prefix,e)
    store.expert = select
    return store


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        rerank = sys.argv[2:]==["rerank"]
        tag = "rerankpanel" if rerank else "refinepanel"
        gpu.store = prepare(rerank)
        gpu.manifest_hash = digest(gpu.store.records)
        for key in KEYS:
            path = Path(f"bench/m5_stream_cuda_{tag}_{key}.json")
            old = gpu.load("cuda_momentpanel_"+key)
            if path.exists():
                result = json.loads(path.read_bytes())
            else:
                torch.cuda.reset_peak_memory_stats()
                result = gpu.run(key,cache_prefix=True)
            audit(key,result,gpu.manifest_hash,set(map(int,gpu.store.records)))
            if not result["prefix_hit"] or any(result[k]!=old[k] for k in
                    ("input_sha256","reference_nll","device","route_counts")):
                raise ValueError("unmatched prefix")
            if not path.exists():
                with path.open("x") as f:
                    json.dump(result,f,indent=2,allow_nan=False)
                    f.write("\n")
            print(key,result["passed"],result["ppl_pct"],flush=True)
