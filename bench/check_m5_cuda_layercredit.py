"""Single-visit prompt layers. Scores depend only on that layer's current IDs."""
import json
from pathlib import Path
import sys
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_mtpcache import KEYS, parse, simulate


def run():
    audit = gpu.load("cuda_exactaudit")
    cases = {}
    if audit["passes"]!=2 or set(audit["cases"])!=set(KEYS):
        raise ValueError("unverified schedule")
    for key in KEYS:
        gpu.check()
        row = gpu.load("cuda_fixedbase_"+key)
        (ids,sizes),freq,cut,layers = parse(row)
        active = torch.where(freq>0)[0].int()
        groups = torch.bincount(active.long()//512,minlength=28).int()
        offset = int(sizes[:cut].sum())
        part = (torch.cat((active,ids[offset:])),torch.cat((groups,sizes[cut:])))
        if len(groups)!=28 or int(groups.min())<10:
            raise ValueError("prompt layout")
        cases[key] = {}
        for tag,cap in (("exact16",2436),("exactfull",5974)):
            v = torch.zeros_like(freq,dtype=torch.int32)
            v[freq[:28*512].argsort(descending=True,stable=True)[:cap*5//6]]=224
            baseline = simulate([part],[(cap,0,v[:0])],v[None,:],activate=28,mtp=True)
            if key==KEYS[0]:
                expected = gpu.load(f"cuda_{tag}_1")["rows"][0]["misses"]
                if int(baseline.sum())!=expected:
                    raise ValueError(f"{tag} replay mismatch")
            # All slots initially empty. During prefill only previous layers
            # can be evicted. Their counts are final at their first access.
            labels,values = ["plain"],[torch.zeros_like(v)]
            for denom in (16,24,32,48):
                labels.append(f"threshold_{denom}")
                values.append(((freq*denom>=row["prompt"]).int()*224))
            for scale in (16,32,48,64):
                labels.append(f"linear_{scale}")
                values.append(((freq*scale*128)//row["prompt"]).clamp(max=255).int())
            bonus = torch.stack(values)
            m = simulate([part],[(cap,0,v[:0])]*len(values),bonus,activate=1,mtp=True)
            if not (m[:,:28]==groups).all() or not torch.equal(baseline[0,:28],groups):
                raise ValueError("unexpected prefill reuse")
            d = torch.cat((baseline,m))[:,28:]
            cases[key][tag] = dict(decode=d.sum(1).tolist(),draft=d[:,layers==28].sum(1).tolist(),
                                   first=d[:,:116].sum(1).tolist())
            print(key,tag,cases[key][tag]["decode"],flush=True)
    return dict(labels=["prompt224"]+labels,cases=cases,device=torch.cuda.get_device_name())


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.device("cuda"):
        result = run()
    with Path("bench/m5_stream_cuda_layercredit.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
