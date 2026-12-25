"""Locate sparse traffic discontinuities without allocating a larger live cache."""
import json
from pathlib import Path
import sys
import torch
from check_m5_cuda_sparsecache import gpu,run
from report_m5_cuda_sparsect import load

if __name__=="__main__":
    gpu.owner=sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.06)
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.device("cuda"):
        result=run(tuple(29*k for k in range(65,79)))
        old=load("sparsecache")
        for key,row in result["cases"].items():
            ref=old["cases"][key]
            if row["digest"]!=ref["digest"] or any(
                    [row[k][0],row[k][-1]]!=ref[k][:2] for k in ("dense","sparse","decode","draft")):
                raise ValueError("unmatched endpoints")
    with Path("bench/m5_stream_cuda_sparseknee.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
