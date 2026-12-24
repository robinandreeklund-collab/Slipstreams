"""Two-by-two matched replay of sublayer 65 frequency and 67 reserve policies."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

import m5_stream_next_router as router
from m5_stream_free import Hybrid
from m5_stream_router_tail import tail,head,metrics


@torch.inference_mode()
def run():
    base = Path.home()/".cache/inferensmotor"
    lines = (base/"mistral5-nano-packed/fixed-prompts.txt").read_text().splitlines()
    plan = json.loads(Path("bench/m5_stream_reserve_plan.json").read_bytes())
    hybrid = Hybrid(base/"mistral5-nano-release",plan)
    labels,logits,switched,groups = [],[],[],[]
    calls = dict(only67=0,both=0)

    def collect(model,d,outputs,original,candidate):
        tokens = np.array(list(map(int,lines[int(d.name[1:])-1].split(","))))
        if not torch.equal(router.read(d,"emb"),model.s.f32("tok_embeddings.weight",rows=tokens)):
            raise ValueError("input drift")
        labels.extend([*tokens[1:],-1])
        groups.extend([int(d.name[1:])]*len(tokens))
        switched.append((original[1].sort(1).values!=candidate[1].sort(1).values).any(1))
        a = tail(model,outputs["original"],original,None)
        b = tail(model,outputs["adaptive-all"],candidate,None)
        old = model.s
        try:
            model.s = hybrid
            c = tail(model,outputs["original"],original,None)
            e = tail(model,outputs["adaptive-all"],candidate,None)
        finally:
            model.s = old
        for key,route in (("only67",original),("both",candidate)):
            calls[key] += int(np.isin(route[1].numpy(),list(hybrid.active)).sum())
        logits.append(head(model,torch.cat([a,b,c,e])).chunk(4))

    control = router.run(collect)
    if control != json.loads(Path("bench/m5_stream_next_router.json").read_bytes()):
        raise ValueError("earlier route drift")
    if min(calls.values())<=0 or not hybrid.decoded:
        raise ValueError("missing reserve exposure")
    targets = torch.tensor(labels)
    switch = torch.cat(switched)
    groups = torch.tensor(groups)
    a,b,c,e = [torch.cat(parts) for parts in zip(*logits)]
    results = {}
    for key,rhs in (("only65",b),("only67",c),("both",e)):
        row = dict(all=metrics(a,rhs,None,torch.ones_like(switch)),prompt=metrics(a,rhs,targets,targets>=0),
                   switched=metrics(a,rhs,None,switch))
        row["ppl_pct"] = 100*math.expm1(row["prompt"]["nll_b"]-row["prompt"]["nll_a"])
        if key=="only65" and row != json.loads(Path("bench/m5_stream_router_tail.json").read_bytes())["dynamic"]:
            raise ValueError("prior tail drift")
        row["per_prompt"] = [metrics(a,rhs,targets,(targets>=0)&(groups==i)) for i in range(1,5)]
        results[key] = row
        print(key,row["ppl_pct"],row["all"],flush=True)
    nll = [results[k]["prompt"]["nll_b"] for k in ("both","only65","only67")]
    interaction = nll[0]-nll[1]-nll[2]+results["both"]["prompt"]["nll_a"]
    return dict(results=results,interaction_nats=interaction,compressed_calls_67=calls,
                active_67=sorted(hybrid.decoded),reserve_sha256=hashlib.sha256(
                    json.dumps(plan,sort_keys=True).encode()).hexdigest())


if __name__=="__main__":
    report = run()
    with Path("bench/m5_stream_two_layers.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
