"""Allocate the fixed restoration budget by measured expert error curves."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import m5_ref as ref
import m5_stream_pilot as codec
import m5_stream_suffix as replay

GRID = (0,1,2,4,8,16)


def allocate(curves, budget):
    # Minimize calibration-only sum of per-expert scores, exactly spending budget.
    table = {0:(0.,())}
    for curve in curves:
        nxt = {}
        for used,(loss,path) in table.items():
            for k,score in curve.items():
                if not np.isfinite(score) or score < 0 or k < 0:
                    raise ValueError("invalid curve")
                total = used+k
                if total <= budget:
                    candidate = (loss+score,path+(k,))
                    if total not in nxt or candidate < nxt[total]:
                        nxt[total] = candidate
        table = nxt
    if budget not in table:
        raise ValueError("infeasible")
    return table[budget]


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    root = Path.home()/".cache/inferensmotor/mistral5-nano-release"
    model = ref.Model(ref.Store(root), json.loads((root/"params.json").read_bytes()))
    plan = json.loads(Path("bench/m5_stream_reserve_plan.json").read_bytes())
    baseline = json.loads(Path("bench/m5_stream_restore_calibration.json").read_bytes())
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
    n = len(np.load(root.parent/"mistral5-ref-out/meng/sub67_moe_topk_ids.npy"))
    records,errors,curves = {},{},[]
    for key,control in baseline["records"].items():
        e = int(key)
        base = f"{replay.PRE}.experts.{e}."
        def parts(suffix):
            return [model.s.raw(base+f"w{i}.weight"+suffix)[0] for i in (1,2)]
        packed = np.concatenate([r.reshape(-1,16) for r in parts("")])
        scales = np.concatenate([r.ravel() for r in parts("_scale")])
        original = model.s.expert(replay.PRE,e)
        hidden = ref.mxfp8_dynamic(model.relu2(x @ original[0].T))
        profile = [a.square().mean(0).numpy() for a in (x,hidden)]
        reference = codec.forward(model,x,original)
        curve = {}
        records[key],errors[key] = {},{}
        for mode,blob in codec.encode(packed,scales,67,e,profile,restore_units=GRID):
            if not mode.startswith("units-"):
                continue
            k = int(mode.split("-")[1])
            row = dict(bytes=len(blob),sha256=hashlib.sha256(blob).hexdigest())
            if k in (0,1) and row != control[("adaptive-all","restore-weighted")[k]]:
                raise ValueError("baseline identity")
            if len(blob) != control["adaptive-all"]["bytes"]+41216*k:
                raise ValueError("unexpected record size")
            decoded = codec.decode(blob,67,e)
            sq = (codec.forward(model,x,decoded)-reference).square().sum(1)
            _,routes,_,weights = inputs[0]
            route = ((routes==e)*weights).sum(1)
            prior = float(sq.mean()*weights.square().mean())*plan["records"][key]["frequency"]/n
            curve[k] = float((sq*route.square()).mean())+prior
            records[key][k] = dict(**row,score=curve[k])
            errors[key][k] = []
            for _,routes,z,weights in inputs:
                ix,slot = torch.where(routes==e)
                if len(ix):
                    diff = codec.forward(model,z[ix],decoded)-codec.forward(model,z[ix],original)
                    errors[key][k].append((ix,diff*weights[ix,slot,None]))
                else:
                    errors[key][k].append(None)
        curves.append(curve)
        print(e,flush=True)
    score,units = allocate(curves,24)
    def combined(i,choices):
        total = torch.zeros_like(inputs[i][2])
        for key,k in zip(records,choices,strict=True):
            pair = errors[key][k][i]
            if pair is not None:
                total[pair[0]] += pair[1]
        return float(total.double().square().sum())
    measured = {}
    for i,name in enumerate(("calibration","calchat")):
        if combined(i,[1]*24) != baseline[name]["restore-weighted"]:
            raise ValueError("baseline error drift")
        measured[name] = combined(i,units)
    size = 8*codec.ROW2+sum(records[e][k]["bytes"] for e,k in zip(records,units,strict=True))
    if size != baseline["payload"]["restore-weighted"]:
        raise ValueError("budget drift")
    print(units,measured,size)
    return dict(records=records,allocation=dict(zip(records,units)),score=score,
                uniform_score=sum(c[1] for c in curves),errors=measured,payload_bytes=size)


if __name__ == "__main__":
    data = run()
    with Path("bench/m5_stream_allocation.json").open("x") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")
