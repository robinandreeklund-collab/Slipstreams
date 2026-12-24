"""Measure the uncalibrated 512-expert layer against frozen CUDA controls."""
import hashlib
import json
from pathlib import Path
import sys
import torch

import check_m5_cuda_panel as gpu
from report_m5_cuda_panel import KEYS,audit
from m5_stream_records import verify


class LayerStore(gpu.Store):
    folder = "layer67-weight-v1"

    def record(self,e):
        path = gpu.LAB/self.folder/f"{e:03d}.msp1"
        return verify(path.read_bytes(),self.records[str(e)])


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    moment = sys.argv[2:]==["moment"]
    layer = gpu.load("cuda_momentpack" if moment else "cuda_layerpack")
    records = layer["experts"]
    if layer["layer"]!=67 or set(map(int,records))!=set(range(512)):
        raise ValueError("incomplete layer")
    protected = moment or sys.argv[2:]==["protected"]
    tag = "momentpanel" if moment else "protectedpanel" if protected else "layerpanel"
    if protected:
        plan = gpu.load("cuda_layerprotect")
        if not plan["passed"] or plan["bytes"]>.85*layer["row2_bytes"]:
            raise ValueError("calibration rejected")
        records = {e:v for e,v in records.items() if int(e) not in plan["keep"]}
    gpu.manifest_hash = hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest()
    if moment:
        if (layer["calibration_sha256"]!=plan["calibration_sha256"] or len(records)!=380 or
                sum(v["bytes"] for v in records.values())+132*gpu.codec.ROW2+64!=plan["bytes"]):
            raise ValueError("moment calibration or budget drift")
    elif protected and (gpu.manifest_hash!=plan["records_sha256"] or len(records)!=380):
        raise ValueError("protection drift")
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        gpu.store = LayerStore({"records":records})
        if moment:
            gpu.store.folder = "layer67-moment-v1"
        for key in KEYS:
            path = Path(f"bench/m5_stream_cuda_{tag}_{key}.json")
            old = gpu.load("cuda_panel_"+key)
            if path.exists():
                result = json.loads(path.read_bytes())
            else:
                torch.cuda.reset_peak_memory_stats()
                result = gpu.run(key)
            audit(key,result,gpu.manifest_hash,set(map(int,records)))
            for field in ("reference_nll","device","route_counts","input_sha256"):
                if old[field]!=result[field]:
                    raise ValueError("baseline changed: "+field)
            if not path.exists():
                with path.open("x") as f:
                    json.dump(result,f,indent=2,allow_nan=False)
                    f.write("\n")
            print(key,result["passed"],result["ppl_pct"],result["kl"],result["first_equal"],flush=True)
