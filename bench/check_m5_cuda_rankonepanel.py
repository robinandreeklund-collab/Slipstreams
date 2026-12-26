"""Run only after both independent routed-error calibration checks improve."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_rankone import unpack
from check_m5_cuda_layerpanel import LayerStore
from check_m5_cuda_pairpanel import candidate,digest
from report_m5_cuda_panel import KEYS,audit


class Adjusted(LayerStore):
    def __init__(self,store,row):
        super().__init__({"records":store.records})
        self.folder = store.folder
        sha = row["rank_sha256"]
        if (len(sha)!=64 or any(c not in "0123456789abcdef" for c in sha) or
                row["order"]!=sorted(map(int,self.records)) or row["rank_bytes"]!=380*3332 or
                row["manifest_sha256"]!=digest(self.records) or row["device"]!=torch.cuda.get_device_name()
                or row["calibration_sha256"]!=digest(gpu.load("cuda_calwide"))
                or row["bytes"]!=gpu.load("cuda_layerprotect")["bytes"]+380*3332
                or row["bytes"]>.85*512*gpu.codec.ROW2 or not row["passed"]
                or set(row["errors"])!={"calibration","calchat"}
                or not all(0<=v["rank"]<v["mixed"] for v in row["errors"].values())):
            raise ValueError("rank gate")
        buf = (gpu.LAB/(sha+".rank")).read_bytes()
        if len(buf)!=380*3332 or hashlib.sha256(buf).hexdigest()!=sha:
            raise ValueError("rank bytes")
        q = gpu.upload(np.frombuffer(buf,np.uint8)).view(380,3332)
        self.factors = dict(zip(row["order"],q.unbind(),strict=True))

    def expert(self,prefix,e):
        w1,w2 = super().expert(prefix,e)
        if self.hybrid and prefix==self.mixed_prefix and e in self.factors:
            # Quality replay only. Fold the outer product in FP32 before the GEMM.
            right,left = unpack(self.factors[e])
            w2 = w2 + left[:,None]*right[None,:]
        return w1,w2


def main(series="rankone"):
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        row = gpu.load("cuda_"+series)
        gpu.store = Adjusted(candidate(67),row)
        gpu.manifest_hash = digest(gpu.store.records)
        for key in KEYS:
            path = Path(f"bench/m5_stream_cuda_{series}panel_{key}.json")
            old = gpu.load("cuda_momentpanel_"+key)
            if path.exists():
                result = json.loads(path.read_bytes())
            else:
                torch.cuda.reset_peak_memory_stats()
                result = gpu.run(key,cache_prefix=True)
                result["rank_sha256"] = row["rank_sha256"]
            audit(key,result,gpu.manifest_hash,set(row["order"]))
            for field in ("reference_nll","device","active","route_counts","input_sha256"):
                if old[field]!=result[field]:
                    raise ValueError("baseline changed: "+field)
            if result["rank_sha256"]!=row["rank_sha256"]:
                raise ValueError("stale rank result")
            if not path.exists():
                with path.open("x") as f:
                    json.dump(result,f,indent=2,allow_nan=False)
                    f.write("\n")
            print(key,result["passed"],result["ppl_pct"],flush=True)


if __name__=="__main__":
    main()
