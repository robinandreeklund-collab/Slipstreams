"""Offline next-use diagnostic on frozen CUDA traces. Never a deployable policy."""
import json
from pathlib import Path
import sys
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_mtpcache import KEYS, parse, simulate


def sanity():
    ids = torch.cat((torch.arange(513),torch.arange(511))).int()
    sizes = torch.tensor([512,1,511],dtype=torch.int32)
    bonus = torch.zeros(2,29*512,dtype=torch.int32)
    result = simulate([(ids,sizes)],[(512,0,ids[:0])]*2,bonus,activate=1,mtp=True,
                      horizons=torch.tensor([0,3],dtype=torch.int32))
    if result.tolist()!=[[512,1,1],[512,1,0]]:
        raise ValueError(f"next-use self-test {result}")


def run():
    sanity()
    controls = gpu.load("cuda_budgetreplay")
    controls["fit16"] = gpu.load("cuda_fitreplay")
    result = {}
    for key in KEYS:
        gpu.check()
        row = gpu.load("cuda_fixedbase_"+key)
        part,freq,cut,layers = parse(row)
        order = freq[:28*512].argsort(descending=True,stable=True)
        result[key] = {}
        for mode,cap in (("fixedtime",5974),("fit16",2436),("fixed16",1885)):
            control = controls[mode]["cases"][key]
            horizons = [0,0,1,7,14,29,58,116,232,100000]
            n = len(horizons)
            bonus = torch.zeros(n,29*512,dtype=torch.int32)
            bonus[1:,order[:cap*5//6]]=224
            m = simulate([part],[(cap,0,bonus[0,:0])]*n,bonus,activate=cut,mtp=True,
                         horizons=torch.tensor(horizons,dtype=torch.int32))
            d = m[:,cut:]
            totals = d.sum(1)
            draft = d[:,layers==28].sum(1)
            if (not (m[:,:cut]==m[:1,:cut]).all() or int(m[0,:cut].sum())!=control["prefill"]
                    or totals[:2].tolist()!=control["decode"] or draft[:2].tolist()!=control["draft"]
                    or totals[-1]!=totals.min()):
                raise ValueError(f"{key} {mode} unmatched replay")
            result[key][mode] = dict(decode=totals.tolist(),draft=draft.tolist())
            print(key,mode,totals.tolist(),flush=True)
    return dict(visit_horizons=horizons,controls=["LRU","prompt224"],cases=result,
                device=torch.cuda.get_device_name(),offline_only=True)


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.device("cuda"):
        result = run()
    with Path("bench/m5_stream_cuda_future.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
