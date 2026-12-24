"""Evaluate calibrated gains against exactly matched CUDA prompt controls."""
import json
from pathlib import Path
import sys
import numpy as np
import torch

import check_m5_cuda_panel as gpu
from report_m5_cuda_gain import audit, read, width
from report_m5_cuda_panel import KEYS, audit as audit_panel


class GainStore(gpu.Store):
    def __init__(self,manifest,row):
        super().__init__(manifest)
        dtype = np.uint8 if width(row)==884 else np.int8
        q = gpu.upload(np.frombuffer(read(row),dtype=dtype).reshape(24,width(row)))
        factors = 1+q.float()/row["scale"]
        if width(row)==884:
            from check_m5_cuda_gain import unpack_ternary
            factors = 1+torch.stack([unpack_ternary(r) for r in q])[:,None,:]/row["scale"]
        elif width(row)==512:
            factors = factors.repeat_interleave(8,dim=1)[:,None,:]
        else:
            factors = factors[:,:,None]
        self.factor = dict(zip(row["order"],factors,strict=True))

    def expert(self,prefix,e):
        w1,w2 = super().expert(prefix,e)
        if self.hybrid and prefix==gpu.replay.PRE and e in self.factor:
            w2 = w2*self.factor[e]
        return w1,w2


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    manifest = gpu.load("mixed_calibration")
    mode = {"wide":"widegain","joint":"jointgain","groups":"groupgain","ternary":"tritgain","rows":"gain"}[sys.argv[2] if len(sys.argv)>2 else "rows"]
    row = gpu.load("cuda_"+mode)
    audit(row,manifest)
    if not row["passed"]:
        raise ValueError("gain calibration failed")
    if mode in ("tritgain","jointgain","widegain"):
        prior = gpu.load("cuda_groupgain")
        for key,err in prior["errors"].items():
            if row["errors"][key]["mixed"]!=err["mixed"] or row["errors"][key]["gain"]>=err["gain"]:
                raise ValueError("does not improve grouped calibration")
    gpu.manifest_hash = row["manifest_sha256"]
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        gpu.store = GainStore(manifest,row)
        for key in KEYS:
            path = Path(f"bench/m5_stream_cuda_{mode}panel_{key}.json")
            old = gpu.load("cuda_panel_"+key)
            if path.exists():
                result = json.loads(path.read_bytes())
            else:
                torch.cuda.reset_peak_memory_stats()
                result = gpu.run(key)
                result["gain_sha256"] = row["gain_sha256"]
            audit_panel(key,result,gpu.manifest_hash,set(row["order"]))
            for field in ("reference_nll","device","active","route_counts","input_sha256"):
                if old[field]!=result[field]:
                    raise ValueError("baseline changed: "+field)
            if result["gain_sha256"]!=row["gain_sha256"]:
                raise ValueError("stale gain result")
            if not path.exists():
                with path.open("x") as f:
                    json.dump(result,f,indent=2,allow_nan=False)
                    f.write("\n")
            print(key,result["passed"],result["ppl_pct"],flush=True)
