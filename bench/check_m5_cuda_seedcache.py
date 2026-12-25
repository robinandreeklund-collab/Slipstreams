"""Match engine preload order on 28-layer original decode without speculative routes."""
import json
from pathlib import Path
import sys
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_answercache import tasks, traces, read, pack, simulate


def check_seed(part,policies,bonus):
    # Independent GPU oracle: stamp in preload order, refresh all hits before eviction.
    flat,sizes = part
    cap = policies[0][0]
    actual = simulate([part],policies,bonus,ordered=True).flatten(1)
    for i,(_,_,seed) in enumerate(policies):
        tags = seed.clone()
        stamp = torch.arange(2,cap+2,dtype=torch.int32)
        expected = []
        for tick,row in enumerate(flat.split(sizes.tolist())[:56],cap+3):
            match = tags[:,None]==row
            hit = match.any(1)
            absent = row[~match.any(0)]
            score = stamp+bonus[i,tags.long()]
            score[hit] = 1000000
            victim = score.argsort(stable=True)[:len(absent)]
            tags[victim] = absent
            stamp[hit] = tick
            stamp[victim] = tick
            expected.append(len(absent))
        if not torch.equal(actual[i,:len(expected)],torch.tensor(expected,dtype=torch.int32)):
            raise ValueError("ordered seed oracle")


def run():
    counts = torch.bincount(torch.cat(traces("calwide")).flatten().long(),minlength=28*512)
    rank = counts.argsort(descending=True,stable=True).int()
    parts,lengths = [],[]
    for key in tasks():
        r = gpu.load("cuda_answertrace_"+key)
        if (not r["correct"] or not r["eos"] or r["device"]!=torch.cuda.get_device_name()
                or r["input_sha256"]!=gpu.load("cuda_answer_"+key)["input_sha256"]):
            raise ValueError("answer drift")
        route = torch.cat([read(r["prefill"],r["prompt_length"]),read(r["routes"],r["positions"])])
        parts.append(pack(route,r["positions"],128))
        lengths.append(r["positions"])

    def report(m,loads):
        seq = m.split([len(y)//28 for _,y in parts],1)
        dec = [x[:,-n:] for x,n in zip(seq,lengths)]
        by_case = torch.stack([x.sum((1,2)) for x in dec],1)
        return dict(total_with_load=(m.sum((1,2))+loads).tolist(),
                    decode=by_case.sum(1).tolist(),by_case=by_case.tolist(),
                    after16=sum(x[:,16:].sum((1,2)) for x in dec).tolist())

    results = {}
    for cap in (2016,4032,5964):
        if not counts[rank[cap-1].long()]:
            raise ValueError("insufficient preload observations")
        bonus = torch.zeros((2,28*512),dtype=torch.int32)
        bonus[1,rank[:cap*5//6].long()] = 112
        for ordered in (False,True):
            seed = rank[:cap].flip(0) if ordered else rank[:0]
            policies = [(cap,0,seed)]*2
            if ordered:
                check_seed(parts[0],policies,bonus)
            stream = simulate(parts,policies,bonus,ordered)
            cold = torch.cat([simulate([p],policies,bonus,ordered) for p in parts],1)
            name = str(cap)+("_seed" if ordered else "_empty")
            results[name] = dict(stream=report(stream,len(seed)),reset=report(cold,len(seed)*len(parts)))
            print(name,results[name]["stream"]["decode"],flush=True)
    return dict(device=torch.cuda.get_device_name(),positions=sum(lengths),
                decode_lengths=dict(zip(tasks(),lengths)),train="calwide",chunk=128,
                policies=["LRU","frequency_top5of6_credit112"],results=results)


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.device("cuda"):
        result = run()
    with Path("bench/m5_stream_cuda_seedcache.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
