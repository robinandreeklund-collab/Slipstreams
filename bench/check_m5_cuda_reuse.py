"""CUDA-only causal reuse screen, measured in transfers, not time."""
import json
from pathlib import Path
import sys
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_mtpcache import KEYS, parse, simulate


def run():
    reference = gpu.load("cuda_budgetreplay")
    result = {}
    for key in KEYS:
        gpu.check()
        row = gpu.load("cuda_fixedbase_"+key)
        part,freq,cut,layers = parse(row)
        order = freq[:28*512].argsort(descending=True,stable=True)
        result[key] = {}
        for mode,cap in (("fixedtime",5974),("fixed16",1885)):
            control = reference[mode]["cases"][key]
            labels,bonuses,strengths = [],[],[]
            for initial in (0,224,112):
                for step in (0,28,84,168):
                    v = torch.zeros_like(freq,dtype=torch.int32)
                    v[order[:cap*5//6]]=initial
                    bonuses.append(v)
                    labels.append(f"prompt{initial}_hit{step}")
                    strengths.append(step)
            bonus = torch.stack(bonuses)
            policies = [(cap,0,bonus[0,:0])]*len(labels)
            m = simulate([part],policies,bonus,activate=cut,mtp=True,
                         reuse=torch.tensor(strengths,dtype=torch.int32))
            d = m[:,cut:]
            draft = d[:,layers==28].sum(1)
            totals = d.sum(1)
            if (not (m[:,:cut].sum(1)==control["prefill"]).all()
                    or totals[[0,4]].tolist()!=control["decode"]
                    or draft[[0,4]].tolist()!=control["draft"]):
                raise ValueError(f"{key} {mode} unmatched replay")
            result[key][mode] = dict(decode=totals.tolist(),draft=draft.tolist(),
                                     late=d[:,len(layers)//2:].sum(1).tolist())
            print(key,mode,totals.tolist(),flush=True)
    return dict(labels=labels,cases=result,device=torch.cuda.get_device_name())


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.device("cuda"):
        result = run()
    with Path("bench/m5_stream_cuda_reuse.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
