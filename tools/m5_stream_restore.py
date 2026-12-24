"""Compare fixed-byte block restoration using calibration activations only."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import m5_ref as ref
import m5_stream_pilot as codec
import m5_stream_suffix as replay


@torch.inference_mode()
def run(split=False, propagated=False):
    torch.set_num_threads(2)
    root = Path.home()/".cache/inferensmotor/mistral5-nano-release"
    model = ref.Model(ref.Store(root), json.loads((root/"params.json").read_bytes()))
    plan = json.loads(Path("bench/m5_stream_reserve_plan.json").read_bytes())
    policy = plan["policies"]["sensitivity"]
    inputs = []
    for key, digest in zip(("calibration","calchat"), [plan["calibration_ids_sha256"],
                          *plan["additional_calibration_sha256"]], strict=True):
        folder = Path(".stream-lab")/key
        tokens = np.array(list(map(int,(folder/"ids.txt").read_text().split(","))), dtype="<i8")
        if hashlib.sha256(tokens.tobytes()).hexdigest() != digest:
            raise ValueError("calibration drift")
        step, = replay.prepare(model, folder, tokens)
        inputs.append(step)
    x = inputs[0][2]
    modes = ("adaptive-all","restore","restore-weighted")
    if propagated:
        modes += ("propagated",)
    variants = [("",None),("-w1",0),("-w2",1)] if split else [("",None)]
    payload = {m:len(policy["keep"])*codec.ROW2 for m in modes}
    sums = [{name+suffix:torch.zeros_like(step[2]) for name in modes for suffix,_ in variants} for step in inputs]
    records = {}
    for e in plan["selected"]:
        if e in policy["keep"]:
            continue
        base = f"{replay.PRE}.experts.{e}."
        def parts(suffix):
            return [model.s.raw(base+f"w{i}.weight"+suffix)[0] for i in (1,2)]
        packed = np.concatenate([r.reshape(-1,16) for r in parts("")])
        scales = np.concatenate([r.ravel() for r in parts("_scale")])
        original = model.s.expert(replay.PRE,e)
        pre = x @ original[0].T
        hidden = ref.mxfp8_dynamic(model.relu2(pre))
        gain = codec.output_gain(pre,original[1],model.clamp) if propagated else None
        profile = [a.square().mean(0).numpy() for a in (x,hidden)]
        rows = records[e] = {}
        for mode,blob in codec.encode(packed,scales,67,e,profile,repair=True,gain=gain):
            if mode not in modes:
                continue
            digest = hashlib.sha256(blob).hexdigest()
            if mode=="adaptive-all" and digest != plan["records"][str(e)]["sha256"]:
                raise ValueError("frozen weights drift")
            if mode!="adaptive-all" and len(blob)-rows["adaptive-all"]["bytes"] != 41216:
                raise ValueError("restoration budget")
            payload[mode] += len(blob)
            decoded = codec.decode(blob,67,e)
            row = rows[mode] = dict(bytes=len(blob),sha256=digest)
            for i,(_,routes,z,weights) in enumerate(inputs):
                ix,slot = torch.where(routes==e)
                if len(ix):
                    actual = codec.forward(model,z[ix],original)
                    for suffix,which in variants:
                        pair = tuple(d if which is None or which == j else o
                                     for j,(d,o) in enumerate(zip(decoded,original,strict=True)))
                        error = codec.forward(model,z[ix],pair)-actual
                        sums[i][mode+suffix][ix] += error*weights[ix,slot,None]
        print(e,flush=True)
    if payload["adaptive-all"] != policy["payload_bytes"] or max(payload.values()) > .85*32*codec.ROW2:
        raise ValueError("budget")
    errors = [{m:float(v.double().square().sum()) for m,v in group.items()} for group in sums]
    if split or propagated:
        frozen = json.loads(Path("bench/m5_stream_restore_calibration.json").read_bytes())
        if any(payload[m] != v for m,v in frozen["payload"].items()) or any(
                records[int(e)][m] != row for e,rows in frozen["records"].items() for m,row in rows.items()):
            raise ValueError("frozen records drift")
        for key,row in zip(("calibration","calchat"),errors,strict=True):
            if any(row[m] != frozen[key][m] for m in frozen["payload"]):
                raise ValueError("combined replay drift")
        if split:
            print(errors)
            return dict(calibration=errors[0],calchat=errors[1])
    print(payload,errors)
    return dict(payload=payload,calibration=errors[0],calchat=errors[1],records=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--split",action="store_true")
    group.add_argument("--propagated",action="store_true")
    args = parser.parse_args()
    report = run(args.split,args.propagated)
    tag = "matrix_split" if args.split else "restore_calibration"
    if args.propagated:
        tag = "propagated_calibration"
    with Path(f"bench/m5_stream_{tag}.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
