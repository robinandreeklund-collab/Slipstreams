"""Isolate two routed positions in a frozen prompt. No fitting or plan changes."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

import m5_ref as ref
import m5_stream_suffix as replay
from m5_stream_answer import guard, LAB


def load(name):
    return json.loads(Path(f"bench/m5_stream_{name}.json").read_bytes())


def fixture(model,key,digest):
    folder = LAB/key
    tokens = np.asarray(list(map(int,(folder/"ids.txt").read_text().split(","))),dtype="<i8")
    if hashlib.sha256(tokens.tobytes()).hexdigest()!=digest:
        raise ValueError("input drift")
    step, = replay.prepare(model,folder,tokens,prompt_only=True)
    return step,tokens


@torch.inference_mode()
def run(key):
    torch.set_num_threads(2)
    guard(True)
    frozen = load("sweep_"+key)
    plan = load("reserve_plan")
    manifest = load("sweep_calibration")
    for obj,expected in [(plan,frozen["control"]["plan_sha256"]),
                         (manifest,frozen["restoration"]["manifest_sha256"])]:
        if hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()!=expected:
            raise ValueError("plan or manifest drift")
    root = Path.home()/".cache/inferensmotor/mistral5-nano-release"
    model = ref.Model(ref.Store(root),json.loads((root/"params.json").read_bytes()),keep_weights=True)
    step,tokens = fixture(model,key,load("transfer_ids")[key])
    cal,_ = fixture(model,"calibration",plan["calibration_ids_sha256"])
    active = set(plan["selected"])-set(plan["policies"]["sensitivity"]["keep"])
    mask = np.isin(step[1].numpy(),list(active))
    pairs = np.argwhere(mask)
    if len(pairs)!=2 or pairs[0,0]==pairs[1,0] or pairs[1,0]>=len(tokens)-1:
        raise ValueError("requires two separate predictor exposures")
    names = ("original",*frozen["results"])
    sums = replay.aggregate(model,[step],set(plan["selected"]),cal[2],{},names,plan,manifest)
    original,changed = sums["original"][0],sums["sweep"][0]
    touched = torch.from_numpy(mask.any(1))
    if not torch.equal(original[~touched],changed[~touched]):
        raise ValueError("unexpected perturbation")
    states = []
    for pos in pairs[:,0]:
        guard()
        patched = original.clone()
        patched[pos] = changed[pos]
        states.append(replay.suffix(model,[step],[patched]))
    for name in ("original","sweep","sensitivity","lossless"):
        states.append(replay.suffix(model,[step],sums[name]))
    states.extend([replay.suffix(model,[step],sums["original"],archived=True),
                   replay.read(step[0],"final_normed")])
    if not all(torch.equal(states[2],s) for s in states[-3:]):
        raise ValueError("reference mismatch")
    guard()
    first,second,base,both,reserve,lossless,_,_ = replay.head(model,torch.cat(states)).chunk(8)
    if not torch.equal(base,lossless):
        raise ValueError("lossless drift")
    targets = torch.tensor([*tokens[1:],-1])
    rows = {}
    for name,logits in (("sweep",both),("sensitivity",reserve),("first",first),("second",second)):
        score = replay.metrics(base,logits,targets,targets>=0)
        if name in frozen["results"] and score!=frozen["results"][name]["prompt_next"]:
            raise ValueError("frozen score changed")
        start = int(pairs[1 if name=="second" else 0,0])
        if not torch.equal(base[:start],logits[:start]):
            raise ValueError("noncausal difference")
        exposed = touched.clone()
        if name in ("first","second"):
            exposed[:] = False
            exposed[start] = True
        loc = replay.route_diagnostics(base,logits,targets,exposed)
        net = sum(loc[k]["net"] for k in ("exposed","unexposed"))
        if not math.isclose(net,score["n"]*(score["nll_b"]-score["nll_a"]),abs_tol=1e-10):
            raise ValueError("loss decomposition drift")
        rows[name] = dict(net=net,locality=loc,prompt=score)
    return dict(key=key,input_sha256=frozen["control"]["input_sha256"],
                manifest_sha256=frozen["restoration"]["manifest_sha256"],
                calls=[dict(position=int(i),rank=int(j)+1,expert=int(step[1][i,j])) for i,j in pairs],
                interaction=rows["sweep"]["net"]-rows["first"]["net"]-rows["second"]["net"],
                rows=rows)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key",choices=list(load("transfer_ids")))
    key = parser.parse_args().key
    result = run(key)
    print(key,{k:r["net"] for k,r in result["rows"].items()})
    with Path(f"bench/m5_stream_isolate_{key}.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
