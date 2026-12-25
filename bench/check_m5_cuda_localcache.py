"""Calibration only. Compare causal prompt-local vs corpus frequency retention."""
import json
from pathlib import Path
import sys
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_answercache import read, traces, pack, simulate


def run():
    corpus = torch.bincount(torch.cat(traces("calwide")).flatten().long(),minlength=28*512)
    corpus_rank = corpus.argsort(descending=True,stable=True)
    rows = {}
    for key,prompt in zip(gpu.load("calplus_ids"),traces("calplus"),strict=True):
        r = gpu.load("cuda_decoderoutes_"+key)
        if r["positions"]!=48 or r["prefill"]!=gpu.load("cuda_allroutes")["cases"][key]["routes"]:
            raise ValueError("unmatched calibration")
        # No information from the answer. Credits apply only AFTER prompt ingestion.
        freq = torch.bincount(prompt.flatten().long(),minlength=28*512)
        rank = corpus_rank[freq[corpus_rank].argsort(descending=True,stable=True)]
        decode = read(r["routes"],48)
        labels,credits = ["LRU"],[torch.zeros_like(freq,dtype=torch.int32)]
        for label,order in (("local",rank),("corpus",corpus_rank)):
            for top in (1344,3360):
                for credit in (56,112,224):
                    v = torch.zeros_like(credits[0])
                    v[order[:top]] = credit
                    labels.append(f"{label}_{top}_{credit}")
                    credits.append(v)
        bonus = torch.stack(credits)
        policies = [(4032,0,bonus[0,:0])]*len(labels)
        rows[key] = {}
        for chunk in (32,128):
            x = pack(torch.cat([prompt,decode]),48,chunk)
            m = simulate([x],policies,bonus,activate=len(x[1])-48*28)
            if not torch.equal(m[:,:-48],m[:1,:-48].expand_as(m[:,:-48])):
                raise ValueError("noncausal prefill")
            rows[key][str(chunk)] = m[:,-48:].reshape(len(labels),3,-1).sum(2)
    result = {}
    for chunk in ("32","128"):
        agg = torch.stack([x[chunk] for x in rows.values()])
        result[chunk] = {label:dict(by16=agg[:,i].sum(0).tolist(),
                                    by_case=agg[:,i].sum(1).tolist()) for i,label in enumerate(labels)}
        print(chunk,agg.sum((0,2)).tolist(),flush=True)
    return dict(device=torch.cuda.get_device_name(),positions=384,cases=list(rows),chunks=result)


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.device("cuda"):
        result = run()
    with Path("bench/m5_stream_cuda_localcache.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
