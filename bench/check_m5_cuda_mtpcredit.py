"""Exploratory draft retention; no throughput claim."""
import json
from pathlib import Path
import sys
import torch
import check_m5_cuda_panel as gpu
from check_m5_cuda_mtpcache import KEYS, parse, simulate, traces


def run():
    base = torch.bincount(torch.cat(traces("calwide")).flatten().long(),minlength=29*512)
    prior = base.argsort(descending=True,stable=True)
    cases = {}
    binary = None
    for key in KEYS:
        gpu.check()
        row = gpu.load("cuda_mtptrace_"+key)
        if (row["input_sha256"]!=gpu.load("cuda_evaltrace_"+key)["input_sha256"]
                or row["binary"]!=(binary or row["binary"])):
            raise ValueError("unmatched trace")
        binary = row["binary"]
        part,counts,cut,layers = parse(row)
        policies,credits,labels = [],[],[]
        for cap in (4031,2030,5974):
            for mode in ("lru","prior","id"):
                if mode=="prior":
                    order = prior[counts[prior].argsort(descending=True,stable=True)]
                else:
                    order = counts.argsort(descending=True,stable=True)
                for draft in ((0,) if mode=="lru" else (0,56,112,168,224,255)):
                    v = torch.zeros_like(base,dtype=torch.int32)
                    if mode!="lru":
                        v[order[order<28*512][:cap*5//6]]=224
                        v[28*512:] = draft
                    policies.append((cap,0,v[:0]))
                    credits.append(v)
                    labels.append(f"{cap}_{mode}_{draft}")
        m = simulate([part],policies,torch.stack(credits),activate=cut,mtp=True)
        if int(m[0].sum())!=row["misses"]:
            raise ValueError(f"{key} CLI {row['misses']} vs replay {int(m[0].sum())}")
        d = m[:,cut:]
        old = gpu.load("cuda_mtpcache")["cases"][key]
        for j,cap in enumerate((4031,2030,5974)):
            if (int(d[labels.index(f"{cap}_lru_0")].sum())!=old["decode"][j*3]
                    or int(d[labels.index(f"{cap}_prior_0")].sum())!=old["decode"][j*3+2]):
                raise ValueError("unmatched controls")
        cases[key] = dict(generated=row["generated"],prefill_visits=cut,
                          decode_visits=len(layers),draft_visits=int((layers==28).sum()),
                          prefill=m[:,:cut].sum(1).tolist(),decode=d.sum(1).tolist(),
                          draft=d[:,layers==28].sum(1).tolist())
        print(key,cases[key]["decode"],flush=True)
    return dict(labels=labels,binary=binary,device=torch.cuda.get_device_name(),capacities=[4031,2030,5974],
                cases=cases)


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.device("cuda"):
        result = run()
    with Path("bench/m5_stream_cuda_mtpcredit.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
