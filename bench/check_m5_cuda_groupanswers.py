"""Diagnostic free answers for the grouped-gain candidate, compared to original CUDA."""
import hashlib
import json
from pathlib import Path
import sys
import torch

import check_m5_cuda_panel as gpu
import check_m5_cuda_answers as answers
from check_m5_cuda_extend import DenseCache
from check_m5_cuda_gainpanel import GainStore
from report_m5_cuda_gain import audit


class CachedGain(DenseCache,GainStore):
    pass


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    manifest = gpu.load("mixed_calibration")
    gain = gpu.load("cuda_groupgain")
    audit(gain,manifest)
    if not gain["passed"]:
        raise ValueError("gain gate")
    answers.manifest_hash = gain["manifest_sha256"]
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        store = CachedGain(manifest,gain)
        raw,dtype = store.raw("output.weight")
        if dtype!="BF16":
            raise ValueError("head dtype")
        head = gpu.upload(raw).view(torch.bfloat16)
        for key in sys.argv[2:]:
            if key not in ("sv","code","tool",*gpu.load("transfer_ids")):
                raise ValueError("unknown fixture")
            path = Path(f"bench/m5_stream_cuda_groupanswer_{key}.json")
            if path.exists():
                continue
            print("start",key,flush=True)
            prior = gpu.load("cuda_answer_"+key)
            torch.cuda.reset_peak_memory_stats()
            stats = answers.run(key,store,head,gain)
            if key.startswith("transfer_"):
                target = gpu.load("transfer_expected")[key]
                stats["target_sha256"] = hashlib.sha256(target.encode()).hexdigest()
            for field in ("reference_steps","reference_correct","reference_eos","input_sha256",
                          "manifest_sha256","target_sha256","device"):
                if stats.get(field)!=prior.get(field):
                    raise ValueError("reference mismatch "+field)
            stats.update(gain_sha256=gain["gain_sha256"],cache_bytes=store.size)
            print(stats,flush=True)
            with path.open("x") as f:
                json.dump(stats,f,indent=2,allow_nan=False)
                f.write("\n")
