"""Freeze protection decisions from meng frequency and calibration alone."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import m5_stream_suffix as test
import m5_stream_pilot as codec
import m5_ref as ref


def plan(base, directory):
    release = base/"mistral5-nano-release"
    model = ref.Model(ref.Store(release), json.loads((release/"params.json").read_bytes()))
    ids = np.load(base/"mistral5-ref-out/meng/sub67_moe_topk_ids.npy")
    freq = np.bincount(ids.ravel(), minlength=512)
    chosen = np.argsort(-freq, kind="stable")[:32].tolist()
    tokens = np.array(list(map(int, (directory/"ids.txt").read_text().split(","))), np.int64)
    (_, routes, z, weights), = test.prepare(model, directory, tokens)
    rows = {}
    for e in chosen:
        prefix = f"{test.PRE}.experts.{e}."
        def parts(suffix):
            return [model.s.raw(prefix+f"w{i}.weight"+suffix)[0] for i in (1, 2)]
        packed = np.concatenate([r.reshape(-1, 16) for r in parts("")])
        scales = np.concatenate([r.ravel() for r in parts("_scale")])
        blob = next(b for name,b in codec.encode(packed,scales,67,e) if name=="adaptive-all")
        y = codec.forward(model,z,model.s.expert(test.PRE,e))
        approx = codec.forward(model,z,codec.decode(blob,67,e))
        error = (approx-y).square().sum(1)
        route = ((routes==e)*weights).sum(1)
        # One prior term per expert based on its frequency and overall mean
        # squared route weight. Maintain coverage for experts with no calls.
        prior = float(error.mean()*weights.square().mean()) * freq[e]/len(ids)
        score = float((error*route.square()).mean()) + prior
        rows[e] = dict(score=score, frequency=int(freq[e]), hits=int((route>0).sum()),
                       bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest())
        print(e,rows[e]["hits"],flush=True)
    by_score = sorted(chosen, key=lambda e:-rows[e]["score"])
    policies = {}
    for name, order in (("frequency",chosen),("sensitivity",by_score)):
        keep = order[:8]
        size = sum(codec.ROW2 if e in keep else rows[e]["bytes"] for e in chosen)
        policies[name] = dict(keep=keep, payload_bytes=size, saving=1-size/(len(chosen)*codec.ROW2))
    digest = hashlib.sha256(tokens.astype("<i8").tobytes()).hexdigest()
    return dict(selected=chosen, calibration_ids_sha256=digest, records=rows, policies=policies)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, default=Path.home()/".cache/inferensmotor")
    ap.add_argument("--calibration",type=Path,required=True)
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    torch.set_num_threads(2)
    with torch.inference_mode():
        report=plan(args.base,args.calibration)
    with args.out.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
