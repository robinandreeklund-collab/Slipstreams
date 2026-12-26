"""Independent development panel for the frozen worst-prompt calibration swaps."""
import json
from pathlib import Path
import sys
import torch
from check_m5_cuda_layerpanel import LayerStore,gpu
from check_m5_cuda_pairpanel import digest
from report_m5_cuda_panel import KEYS,audit


def evaluate():
    plan=gpu.load("cuda_robustkeep")
    pack=gpu.load("cuda_momentpack")
    keep=set(gpu.load("cuda_layerprotect")["keep"])
    for i,j in plan["swaps"]:
        if i in keep or j not in keep:
            raise ValueError("invalid swap")
        keep.remove(j)
        keep.add(i)
    records={k:v for k,v in pack["experts"].items() if int(k) not in keep}
    if (sorted(keep)!=plan["keep"] or len(records)!=380 or pack["layer"]!=67
            or not plan["passed"] or plan["device"]!=torch.cuda.get_device_name()
            or digest(records)!=plan["records_sha256"] or digest(gpu.load("cuda_calwide"))!=plan["calibration_sha256"]
            or sum(v["bytes"] for v in records.values())+132*gpu.codec.ROW2+64!=plan["bytes"]
            or plan["bytes"]>.85*pack["row2_bytes"]):
        raise ValueError("invalid plan")
    gpu.store=LayerStore({"records":records})
    gpu.store.folder="layer67-moment-v1"
    gpu.manifest_hash=digest(records)
    for key in KEYS:
        path=Path(f"bench/m5_stream_cuda_robustpanel_{key}.json")
        old=gpu.load("cuda_momentpanel_"+key)
        if path.exists():
            result=json.loads(path.read_bytes())
        else:
            torch.cuda.reset_peak_memory_stats()
            result=gpu.run(key,cache_prefix=True)
        audit(key,result,gpu.manifest_hash,set(map(int,records)))
        for field in ("reference_nll","device","route_counts","input_sha256"):
            if old[field]!=result[field]:
                raise ValueError("baseline changed: "+field)
        if not path.exists():
            with path.open("x") as f:
                json.dump(result,f,indent=2,allow_nan=False)
                f.write("\n")
        print(key,result["passed"],result["ppl_pct"],result["kl"],result["first_equal"],flush=True)


if __name__=="__main__":
    gpu.owner=sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    with torch.inference_mode(),torch.device("cuda"):
        evaluate()
