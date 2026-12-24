"""Diagnostic-only replay speed. Require exact agreement with frozen panel results."""
import hashlib
import json
from pathlib import Path
import statistics
import sys
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_expand import Expand
from check_m5_cuda_pairpanel import candidate,digest
from report_m5_cuda_panel import audit


def run():
    verified = gpu.load("cuda_expand")
    store = candidate(67)
    gpu.manifest_hash = digest(store.records)
    gpu.store = store
    if (verified["records"]!=gpu.manifest_hash or verified["device"]!=torch.cuda.get_device_name()
            or verified["verified_values"]!=892*gpu.codec.N
            or verified["source_sha256"]!=hashlib.sha256(Path("tools/m5_stream_expand.cu").read_bytes()).hexdigest()):
        raise ValueError("unverified direct expansion")
    ref = store.expert
    direct = Expand(store).expert
    keys = ("sv","code","tools","transfer_sv","dispatch_en","breadth_ja","fare_fr","breadth_ar")
    results = {}
    for j,key in enumerate(keys):
        old = gpu.load("cuda_momentpanel_"+key)
        times = {}
        modes = (("baseline",ref),("direct",direct))
        for mode,fn in (modes if j%2 else modes[::-1]):
            gpu.check()
            store.expert = fn
            row = gpu.run(key,cache_prefix=True)
            audit(key,row,gpu.manifest_hash,set(map(int,store.records)))
            if not row["prefix_hit"] or any(row[k]!=v for k,v in old.items()
                                             if k not in ("seconds","peak_allocated")):
                raise ValueError("cached replay drift: "+key)
            times[mode] = row["seconds"]
        results[key] = times
        print(key,times,flush=True)
    return dict(records=gpu.manifest_hash,device=torch.cuda.get_device_name(),seconds=results,
                median_ratio=statistics.median(v["direct"]/v["baseline"] for v in results.values()))


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        result = run()
    with Path("bench/m5_stream_cuda_replaytime.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
