"""CUDA placement replay including real MTP and multi-token verification visits."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_batchcache import traces, simulate
from check_m5_cuda_mtptrace import KEYS


def parse(row,schedule=False,prompt_ids=False,*,record=None,paired=False):
    name = record if record is not None else row["routes"]+".bin"
    if Path(name).name!=name or not name.endswith(".bin"):
        raise ValueError("invalid trace name")
    raw = (gpu.LAB/"mtptraces"/name).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=row["routes"]:
        raise ValueError("route drift")
    x = gpu.upload(np.frombuffer(raw,"<i4"))
    if len(x)!=row["entries"] or x[-1]!=-1 or x.min()<-1 or x.max()>=29*512:
        raise ValueError("invalid trace")
    end = torch.where(x==-1)[0]
    widths = torch.diff(torch.nn.functional.pad(end,(1,0),value=-1))-1
    ids = x[x>=0].long()
    if (len(ids)!=row["choices"] or widths.min()<10 or (widths%10).any()
            or (ids.reshape(-1,10).sort(1).values.diff(dim=1)<=0).any()):
        raise ValueError("invalid expert count")
    visits = torch.arange(len(end)).repeat_interleave(widths)
    layers = ids[widths.cumsum(0)-1]//512
    if not torch.equal(layers[visits],ids//512):
        raise ValueError("mixed layer visit")
    # spec_read calls mtp_step with experts=false for history updates.
    boundary = 28*row["prompt"]*10
    cut = int(torch.searchsorted(widths.cumsum(0),boundary))+1
    counts = torch.bincount(ids[:boundary],minlength=29*512)
    expected = torch.full((29,),row["prompt"]*10)
    expected[-1] = 0
    if (int(widths[:cut].sum())!=boundary or not torch.equal(counts.view(29,512).sum(1),expected)
            or not (layers[cut:]==28).any()):
        raise ValueError("prefill split")
    # Coalesce duplicate batch requests exactly like place_core.
    if paired:
        unique,multiplicity = torch.unique(visits*16384+ids,sorted=True,return_counts=True)
    else:
        unique = torch.unique(visits*16384+ids,sorted=True)
    sizes = torch.bincount(unique//16384,minlength=len(end)).int()
    result = (unique.remainder(16384).int(),sizes),counts,cut,layers[cut:]
    if paired:
        active=unique//16384>=cut
        if multiplicity[active].max()>2 or (widths[cut:]>20).any():
            raise ValueError("expected at most two decode rows")
        return (*result,(active & (multiplicity==2)).int())
    if prompt_ids:
        # Stable by layer preserves actual token order within prefill.
        pre = ids[:boundary].reshape(-1,10)
        seq = pre[(pre[:,0]//512).argsort(stable=True)].reshape(28,row["prompt"],10)
        if not (seq//512==torch.arange(28)[:,None,None]).all():
            raise ValueError("invalid prompt order")
        return (*result,seq)
    if schedule:
        visits = torch.stack((layers,widths.cumsum(0)-widths,widths),1).int().contiguous()
        return (*result,visits.cpu(),ids.remainder(512).int())
    return result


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
        order = prior[counts[prior].argsort(descending=True,stable=True)]
        policies,credits = [],[]
        for cap in (4031,2030,5974):
            for mode in ("lru","all","trunk"):
                v = torch.zeros_like(base,dtype=torch.int32)
                if mode=="all":
                    v[order[:cap*5//6]]=224
                if mode=="trunk":
                    v[order[order<28*512][:cap*5//6]]=224
                policies.append((cap,0,v[:0]))
                credits.append(v)
        m = simulate([part],policies,torch.stack(credits),activate=cut,mtp=True)
        if int(m[0].sum())!=row["misses"]:
            raise ValueError(f"{key} CLI {row['misses']} vs replay {int(m[0].sum())}")
        d = m[:,cut:]
        cases[key] = dict(generated=row["generated"],prefill_visits=cut,
                          decode_visits=len(layers),draft_visits=int((layers==28).sum()),
                          prefill=m[:,:cut].sum(1).tolist(),decode=d.sum(1).tolist(),
                          draft=d[:,layers==28].sum(1).tolist())
        print(key,cases[key]["decode"],flush=True)
    return dict(binary=binary,device=torch.cuda.get_device_name(),capacities=[4031,2030,5974],
                modes=["lru","all","trunk"],cases=cases)


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.device("cuda"):
        result = run()
    with Path("bench/m5_stream_cuda_mtpcache.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
