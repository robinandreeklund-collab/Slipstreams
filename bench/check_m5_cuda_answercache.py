"""Frozen demand-retention vs empty LRU on complete generated answers."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_answertrace import tasks
from check_m5_cuda_batchcache import traces, simulate, pack, serial


def read(digest,n):
    raw = (gpu.LAB/"allroutes"/(digest+".bin")).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=digest:
        raise ValueError("trace checksum")
    x = gpu.upload(np.frombuffer(raw,"<i2").reshape(n,28,10)).int().sort(2).values
    if x.min()<0 or x.max()>=512 or (x.diff(dim=2)<=0).any():
        raise ValueError("expert ID")
    return x+512*torch.arange(28,dtype=torch.int32)[None,:,None]


def run():
    train = torch.cat(traces("calwide"))
    counts = torch.bincount(train.flatten().long(),minlength=28*512)
    rank = counts.argsort(descending=True,stable=True).int()
    bonus = torch.zeros((2,28*512),dtype=torch.int32)
    bonus[1,rank[:3360].long()] = 112
    policies = [(4032,0,rank[:0])]*2
    test,lengths = [],[]
    for key in tasks():
        r = gpu.load("cuda_answertrace_"+key)
        if (r["input_sha256"]!=gpu.load("cuda_answer_"+key)["input_sha256"]
                or r["device"]!=torch.cuda.get_device_name() or not r["correct"]
                or not r["eos"] or r["positions"]!=r["limit"]):
            raise ValueError("unmatched trace")
        test.append(torch.cat((read(r["prefill"],r["prompt_length"]),read(r["routes"],r["positions"]))))
        lengths.append(r["positions"])
    trial = simulate([pack(test[0],lengths[0],1)],policies,bonus)
    if not torch.equal(trial[:1],serial(test[0],policies[:1])):
        raise ValueError("serial parity")
    results = {}
    for chunk in (32,256):
        parts = [pack(part,n,chunk) for part,n in zip(test,lengths)]
        stream = simulate(parts,policies,bonus)
        cold = torch.cat([simulate([part],policies,bonus) for part in parts],1)
        def breakdown(m):
            chunks = m.split([len(y)//28 for _,y in parts],dim=1)
            dec = [c[:,-n:] for c,n in zip(chunks,lengths)]
            by_case = torch.stack([x.sum((1,2)) for x in dec],dim=1)
            early = torch.stack([x[:,:16].sum((1,2)) for x in dec],dim=1)
            return dict(total=m.sum((1,2)).tolist(),decode=by_case.sum(1).tolist(),
                        first16=early.sum(1).tolist(),rest=(by_case-early).sum(1).tolist(),
                        by_case=by_case.tolist())
        results[chunk] = dict(stream=breakdown(stream),reset=breakdown(cold))
        print(chunk,results[chunk]["stream"]["decode"],flush=True)
    return dict(device=torch.cuda.get_device_name(),positions=sum(lengths),
                decode_lengths=dict(zip(tasks(),lengths)),train="calwide",evaluate="answers",
                policies=["LRU","frequency_top3360_credit112"],slots=4032,chunks=results)


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.device("cuda"):
        result = run()
    with Path("bench/m5_stream_cuda_answercache.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
