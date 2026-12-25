"""CUDA replay with causal prompt-only recency features. Exploratory, not E2E."""
import json
from pathlib import Path
import sys
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_mtpcache import KEYS, parse, simulate


def run():
    controls = gpu.load("cuda_budgetreplay")
    controls["fit16"] = gpu.load("cuda_fitreplay")
    cases = {}
    for key in KEYS:
        gpu.check()
        row = gpu.load("cuda_fixedbase_"+key)
        part,freq,cut,layers,seq = parse(row,prompt_ids=True)
        if row["prompt"]<32:
            raise ValueError("short prompt")
        features = {"count":freq}
        for width in (8,32):
            tail = torch.bincount(seq[:,-width:].flatten(),minlength=29*512)
            features[f"tail{width}"] = freq*width+tail*row["prompt"]
        # Distinct temporal regions avoids overvaluing a short repeated phrase.
        spans = torch.stack([torch.bincount(x.flatten(),minlength=29*512)>0
                             for x in seq.tensor_split(8,dim=1)]).sum(0)
        features["spread"] = spans*8+freq
        cases[key] = {}
        for mode,cap in (("fixedtime",5974),("fit16",2436),("fixed16",1885)):
            control = controls[mode]["cases"][key]
            labels = ["LRU"]
            values = [torch.zeros_like(freq,dtype=torch.int32)]
            for label,metric in features.items():
                order = metric[:28*512].argsort(descending=True,stable=True)
                n = cap*5//6
                for curve in ("step","ramp","tier"):
                    v = torch.zeros_like(values[0])
                    if curve=="step":
                        v[order[:n]] = 224
                    elif curve=="ramp":
                        v[order[:2*n]] = (255-(torch.arange(2*n)*255//(2*n))).int()
                    else:
                        v[order[:2*n]] = 56
                        v[order[:n]] = 140
                        v[order[:n//2]] = 255
                    labels.append(label+"_"+curve)
                    values.append(v)
            bonus = torch.stack(values)
            m = simulate([part],[(cap,0,bonus[0,:0])]*len(values),bonus,activate=cut,mtp=True)
            d = m[:,cut:]
            totals = d.sum(1)
            if (not (m[:,:cut]==m[:1,:cut]).all() or int(m[0,:cut].sum())!=control["prefill"]
                    or totals[:2].tolist()!=control["decode"]):
                raise ValueError("unmatched controls")
            cases[key][mode] = dict(decode=totals.tolist(),draft=d[:,layers==28].sum(1).tolist(),
                                    late=d[:,len(layers)//2:].sum(1).tolist())
            print(key,mode,totals.tolist(),flush=True)
    return dict(labels=labels,cases=cases,device=torch.cuda.get_device_name())


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.device("cuda"):
        result = run()
    with Path("bench/m5_stream_cuda_tailcredit.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
