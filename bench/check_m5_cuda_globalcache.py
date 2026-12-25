"""Causal global placement replay. Counts only; not a speed or full-engine test."""
import ctypes
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

import check_m5_cuda_panel as gpu


def traces(suite):
    rows = gpu.load("cuda_allroutes")
    if len(rows["layers"])!=28 or rows["device"]!=torch.cuda.get_device_name():
        raise ValueError("unmatched hardware or geometry")
    parts = []
    for key,sha in gpu.load(suite+"_ids").items():
        row = rows["cases"][key]
        raw = (gpu.LAB/"allroutes"/(row["routes"]+".bin")).read_bytes()
        if sha!=row["input_sha256"] or hashlib.sha256(raw).hexdigest()!=row["routes"]:
            raise ValueError("trace identity")
        x = gpu.upload(np.frombuffer(raw,"<i2").reshape(row["positions"],28,10)).int().sort(2).values
        if x.min()<0 or x.max()>=512 or (x.diff(dim=2)<=0).any():
            raise ValueError("invalid local coordinates")
        parts.append((x+512*torch.arange(28,dtype=torch.int32)[None,:,None]).contiguous())
    return parts


def simulate(x,policies):
    gpu.check()
    trace = x.reshape(-1,10).contiguous()
    p = len(policies)
    tags = torch.full((p,8192),-1,dtype=torch.int32)
    index = torch.full((p,28*512),-1,dtype=torch.int32)
    caps = torch.tensor([a for a,_,_ in policies],dtype=torch.int32)
    pins = torch.tensor([b for _,b,_ in policies],dtype=torch.int32)
    for i,(cap,pin,seed) in enumerate(policies):
        if not (0<=pin<=len(seed)<=cap<=8192 and cap-pin>=10 and len(seed.unique())==len(seed)):
            raise ValueError("placement shape")
        tags[i,:len(seed)] = seed
        index[i,seed.long()] = torch.arange(len(seed),dtype=torch.int32)
    stamps = torch.zeros_like(tags)
    misses = torch.full((p,len(trace)),-1,dtype=torch.int32)
    status = torch.zeros(1,dtype=torch.int32)
    dll = ctypes.CDLL(str((gpu.LAB/"m5_stream_cache.dll").resolve()))
    fn = dll.simulate_cache
    fn.argtypes = [ctypes.c_void_p,ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*8
    fn.restype = ctypes.c_int
    args = (trace,caps,pins,tags,index,stamps,misses,status)
    if any(v.dtype!=torch.int32 or not v.is_contiguous() or not v.is_cuda for v in args):
        raise ValueError("CUDA ABI")
    rc = fn(torch.cuda.current_stream().cuda_stream,p,len(trace),*[v.data_ptr() for v in args])
    if rc or int(status) or misses.min()<0 or misses.max()>10:
        raise ValueError(f"CUDA cache replay {rc}, {int(status)}")
    for i,(cap,pin,seed) in enumerate(policies):
        used = tags[i]>=0
        if (not torch.equal(tags[i,:pin],seed[:pin]) or int(used.sum())>cap
                or not torch.equal(index[i,tags[i,used].long()].long(),torch.where(used)[0])):
            raise ValueError("placement invariants")
    return misses.reshape(p,len(x),28)


def check(test):
    # Independent GPU oracle: repeatedly select the lowest stamped slot.
    flat = test[:3].reshape(-1,10)
    cap = 37
    seed = flat[:3].flatten()[:23].int()
    for pin in (0,11):
        trial = simulate(test[:3],[(cap,pin,seed)])[0].flatten()
        tags = torch.full((cap,),-1,dtype=torch.int32)
        tags[:len(seed)] = seed
        stamp = torch.zeros_like(tags)
        stamp[:pin] = 1000000
        totals = []
        for t,row in enumerate(flat,1):
            match = tags[:,None]==row
            hit = match.any(1)
            stamp[hit] = t
            stamp[:pin] = 1000000
            absent = row[~match.any(0)]
            slots = stamp.argsort(stable=True)[:len(absent)]
            tags[slots] = absent
            stamp[slots] = t
            totals.append((~match.any(0)).sum())
        if not torch.equal(trial.long(),torch.stack(totals)):
            raise ValueError("torch placement control")


def run():
    train = torch.cat(traces("calwide"))
    test = traces("calplus")
    check(test[0])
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
    results = {}
    for i,(cap,fixed,seed) in enumerate(policies):
        a,b = stream[i],cold[i]
        results[labels[i]] = dict(slots=cap,pinned=fixed,seed=len(seed),misses=int(a.sum()),
            misses_by_layer=a.sum(0).tolist(),reset_misses=int(b.sum()),
            total_with_seed=int(a.sum())+len(seed),reset_with_seed=int(b.sum())+len(seed)*len(test))
    return dict(device=torch.cuda.get_device_name(),positions=stream.shape[1],calls=stream.shape[1]*280,
                train="calwide",evaluate="calplus",policies=results)


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.device("cuda"):
        result = run()
    for k,v in result["policies"].items():
        print(k,v["misses"],v["reset_misses"],flush=True)
    with Path("bench/m5_stream_cuda_globalcache.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
