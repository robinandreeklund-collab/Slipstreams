"""Require exact agreement with a separate CUDA placement replay on both CLI arms."""
import json
from pathlib import Path
import sys
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_mtpcache import KEYS, parse, simulate


def run():
    pairs = gpu.load("cuda_fixedpair")
    cap = pairs["slots"]
    result = {}
    for key in KEYS:
        gpu.check()
        row = gpu.load("cuda_fixedbase_"+key)
        part,freq,cut,layers = parse(row)
        order = freq[:28*512].argsort(descending=True,stable=True)
        bonus = torch.zeros(2,29*512,dtype=torch.int32)
        bonus[1,order[:cap*5//6]]=224
        m = simulate([part],[(cap,0,bonus[0,:0])]*2,bonus,activate=cut,mtp=True)
        if (m.sum(1).tolist()!=pairs["cases"][key]["misses"]
                or not torch.equal(m[0,:cut],m[1,:cut])):
            raise ValueError(f"{key} mismatch {m.sum(1).tolist()}")
        d = m[:,cut:]
        result[key] = dict(prefill=int(m[0,:cut].sum()),decode=d.sum(1).tolist(),
                           draft=d[:,layers==28].sum(1).tolist(),generated=row["generated"])
        print(key,result[key],flush=True)
    return dict(device=torch.cuda.get_device_name(),cases=result)


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.device("cuda"):
        result = run()
    with Path("bench/m5_stream_cuda_fixedreplay.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
