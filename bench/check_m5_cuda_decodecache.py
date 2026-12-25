"""Separate generated-token cache misses from serialized prompt traffic."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_globalcache import traces, check, simulate


def run():
    train = torch.cat(traces("calwide"))
    prompts = traces("calplus")
    original = gpu.load("cuda_allroutes")["cases"]
    keys = gpu.load("calplus_ids")
    test, lengths = [], []
    for key,prompt in zip(keys,prompts,strict=True):
        r = gpu.load("cuda_decoderoutes_"+key)
        if (r["input_sha256"]!=keys[key] or r["prefill"]!=original[key]["routes"]
                or r["device"]!=torch.cuda.get_device_name() or not 0<r["positions"]<=r["limit"]==48
                or (r["positions"]<48 and not r["eos"])):
            raise ValueError("unmatched trace")
        raw = (gpu.LAB/"allroutes"/(r["routes"]+".bin")).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=r["routes"]:
            raise ValueError("decode checksum")
        x = gpu.upload(np.frombuffer(raw,"<i2").reshape(r["positions"],28,10)).int().sort(2).values
        if x.min()<0 or x.max()>=512 or (x.diff(dim=2)<=0).any():
            raise ValueError("expert ID")
        decode = x+512*torch.arange(28,dtype=torch.int32)[None,:,None]
        test.append(torch.cat((prompt,decode)))
        lengths.append(len(decode))
    check(test[0][-lengths[0]:])
    counts = torch.bincount(train.flatten().long(),minlength=28*512)
    local = counts.reshape(28,512).argsort(dim=1,descending=True,stable=True)
    by_layer = (local+512*torch.arange(28)[:,None]).T.flatten().int()
    by_freq = counts.argsort(descending=True,stable=True).int()
    policies,labels = [],[]
    for per in (72,144,216):
        cap = per*28
        policies.append((cap,0,by_freq[:0]))
        labels.append(f"{per}_empty")
        for order,rank in (("freq",by_freq),("equal",by_layer)):
            for fraction in (0,1,2,3,4,5):
                fixed = cap*fraction//6
                # Preload the same set. Evict least frequent unpinned seeds first.
                seed = torch.cat((rank[:fixed],rank[fixed:cap].flip(0)))
                policies.append((cap,fixed,seed))
                labels.append(f"{per}_{order}_{fraction}")
    stream = simulate(torch.cat(test),policies)
    cold = torch.cat([simulate(part,policies) for part in test],dim=1)
    def breakdown(m):
        chunks = m.split([len(part) for part in test],dim=1)
        return torch.stack([c[:,-n:].sum((1,2)) for c,n in zip(chunks,lengths)],dim=1)
    a,b = breakdown(stream),breakdown(cold)
    results = {}
    for i,(cap,fixed,seed) in enumerate(policies):
        results[labels[i]] = dict(slots=cap,pinned=fixed,seed=len(seed),
            decode=int(a[i].sum()),decode_by_case=a[i].tolist(),
            reset_decode=int(b[i].sum()),reset_decode_by_case=b[i].tolist(),
            all_with_seed=int(stream[i].sum())+len(seed),
            reset_all_with_seed=int(cold[i].sum())+len(seed)*len(test))
    return dict(device=torch.cuda.get_device_name(),positions=sum(lengths),
                decode_lengths=dict(zip(keys,lengths)),train="calwide",evaluate="calplus",
                policies=results)


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.device("cuda"):
        result = run()
    for k,v in result["policies"].items():
        print(k,v["decode"],v["reset_decode"],flush=True)
    with Path("bench/m5_stream_cuda_decodecache.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
