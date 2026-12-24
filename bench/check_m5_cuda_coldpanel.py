"""Audit mixed and all-narrow records on frozen CUDA prefixes."""
import json
from pathlib import Path
import sys
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_coldpack import Narrow
from check_m5_cuda_pairpanel import candidate,digest
from check_m5_cuda_expand import Expand
from m5_stream_records import verify
from report_m5_cuda_panel import KEYS,audit


def prepare():
    store = candidate(67)
    layer = gpu.load("cuda_momentpack")
    fit = gpu.load("cuda_coldpack")
    narrow = set(fit["narrow"])
    records = fit["records"]
    size = 128+len(fit["keep"])*gpu.codec.ROW2+sum(r["bytes"] for r in records.values())
    if (fit["device"]!=torch.cuda.get_device_name() or fit["calibration_sha256"]!=layer["calibration_sha256"]
            or size!=fit["bytes"] or size>.85*layer["row2_bytes"] or fit["manifest_sha256"]!=digest(records)
            or set(map(int,records))!=set(range(512))-set(fit["keep"]) or len(narrow)!=173
            or not narrow<=set(map(int,records)) or any(row!=layer["experts"][e]
                for e,row in records.items() if int(e) not in narrow)):
        raise ValueError("unverified compact plan")
    store.records = records
    decoder = Narrow()
    direct = Expand(store)
    baseline = store.expert
    def select(prefix,e):
        if store.hybrid and prefix==store.mixed_prefix and str(e) in records:
            if e in narrow:
                path = gpu.LAB/"layer67-cold-v1"/f"{e:03d}.msp1"
                blob = verify(path.read_bytes(),records[str(e)])
                actual = decoder.decode(blob,e)
                store.used.add(e)
                return [x.view(shape) for x,shape in zip(actual.chunk(2),gpu.codec.SHAPES,strict=True)]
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
        tag = "coldpanel"
        gpu.store = prepare()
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
