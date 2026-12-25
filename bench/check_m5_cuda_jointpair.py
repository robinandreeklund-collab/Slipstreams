"""Same-byte comparison of two-layer protection fitted from twice the calibration coverage."""
import json
from pathlib import Path
import sys
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_pairpanel import candidate,digest,run
from check_m5_cuda_expand import Expand
from report_m5_cuda_panel import KEYS,audit


def prepare(f):
    rank = gpu.load("cuda_jointrank")[str(f)]
    pack = gpu.load("cuda_pack65" if f==65 else "cuda_momentpack")
    keep = sorted(range(512),key=lambda e:-rank["scores"][e])[:140 if f==65 else 134]
    records = {e:v for e,v in pack["experts"].items() if int(e) not in keep}
    if (rank["keep"]!=keep or digest(records)!=rank["manifest_sha256"]
            or rank["candidate"]["total"]>=rank["original"]["total"]
            or rank["bytes"]!=gpu.load("cuda_budgetfiles")[int(f==67)]["bytes"]):
        raise ValueError("calibration or budget drift")
    store = candidate(f)
    store.records = records
    direct = Expand(store)
    baseline = store.expert
    store.hybrid = True
    for e in sorted(map(int,records)):
        gpu.check()
        a,b = baseline(store.mixed_prefix,e),direct.expert(store.mixed_prefix,e)
        if not all(torch.equal(x.view(torch.int32),y.view(torch.int32)) for x,y in zip(a,b,strict=True)):
            raise ValueError("CUDA decode mismatch")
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
        early,late = prepare(65),prepare(67)
        gpu.manifest_hash = digest(late.records)
        for key in KEYS:
            gpu.store = late
            control = Path(f"bench/m5_stream_cuda_jointcontrol_{key}.json")
            old = gpu.load("cuda_panel_"+key)
            if control.exists():
                row = json.loads(control.read_bytes())
            else:
                row = gpu.run(key,cache_prefix=True)
            audit(key,row,gpu.manifest_hash,set(map(int,late.records)))
            if not row["prefix_hit"] or any(row[k]!=old[k] for k in
                    ("input_sha256","reference_nll","device","route_counts")):
                raise ValueError("unmatched control")
            if not control.exists():
                with control.open("x") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                    f.write("\n")
            path = Path(f"bench/m5_stream_cuda_jointpair_{key}.json")
            if path.exists():
                continue
            row = run(key,early,late,control="jointcontrol")
            if not row["prefix_hit"]:
                raise ValueError("missing early snapshot")
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            print(key,row["switched"],row["results"]["both"]["ppl_pct"],flush=True)
