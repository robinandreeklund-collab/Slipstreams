"""Change only dictionary selection using regularized block input moments."""
import hashlib
import json
from pathlib import Path
import zlib

import numpy as np
import torch

import m5_ref as ref
import m5_stream_pilot as codec
import m5_stream_suffix as replay


def moments(x):
    if x.ndim != 2 or not len(x) or x.shape[1]%32 or not np.isfinite(x).all():
        raise ValueError("invalid calibration input")
    blocks = x.reshape(len(x),-1,32).transpose(1,0,2).copy()
    gram = blocks.transpose(0,2,1) @ blocks / len(x)
    diag = np.arange(32)
    gram *= .5
    gram[:,diag,diag] += .5*gram[:,diag,diag] + .5*gram[:,diag,diag].mean()
    return gram


def choose(codes,books,gram):
    # Within one block the MXFP4 exponent is shared by all candidates.
    # Its square cancels out when choosing a dictionary.
    values = ref.E2M1
    nearest = np.abs(books.astype(np.float32)[:,:,None]-values).argmin(1)
    residual = values-books[np.arange(len(books))[:,None],nearest].astype(np.float32)
    blocks = codes.reshape(-1,len(gram),32).transpose(1,0,2).copy()
    best = np.full(blocks.shape[:2],np.inf,np.float32)
    ids = np.zeros(best.shape,np.uint8)
    for k,row in enumerate(residual):
        err = row[blocks]
        loss = np.einsum("ijk,ijk->ij",err@gram,err)
        take = loss<best
        best[take] = loss[take]
        ids[take] = k
    if not np.isfinite(best).all():
        raise ValueError("invalid block score")
    ids = ids.T.ravel()
    return ids,nearest[ids[:,None],codes].astype(np.uint8)


def refine(codes,books,gram,ids,q):
    """One exact coordinate sweep per block, freezing its selected book."""
    blocks = codes.reshape(-1,len(gram),32).transpose(1,0,2)
    selected = books[ids].astype(np.float32).reshape(*blocks.shape[:2][::-1],8).transpose(1,0,2)
    indices = q.reshape(-1,len(gram),32).transpose(1,0,2).copy()
    err = ref.E2M1[blocks]-np.take_along_axis(selected,indices,axis=2)
    for j in range(32):
        # Minimize (err - delta * unit_j)' G (err - delta * unit_j).
        dot = np.einsum("ijk,ik->ij",err,gram[:,:,j])
        current = np.take_along_axis(selected,indices[:,:,j,None],axis=2)
        delta = selected-current
        change = delta*(delta*gram[:,None,j,j,None]-2*dot[:,:,None])
        best = change.argmin(2)
        take = change.min(2)<0
        err[:,:,j] -= np.where(take,np.take_along_axis(delta,best[:,:,None],axis=2)[:,:,0],0)
        indices[:,:,j][take] = best[take]
    return indices.transpose(1,0,2).reshape(q.shape)


def encode(packed,scales,e,x,h,sweep=False):
    codes = codec.nibbles(packed)
    books,old,_ = codec.adaptive(codes)
    pairs = []
    for part,a in zip(np.split(codes,2),(x,h)):
        gram = moments(a.numpy())
        idx,quant = choose(part,books,gram)
        if sweep:
            quant = refine(part,books,gram,idx,quant)
        pairs.append((idx,quant))
    ids = np.concatenate([p[0] for p in pairs])
    q = np.concatenate([p[1] for p in pairs])
    payload = (bytes([255])*(len(ids)//8) + books.tobytes() +
               (ids[::2] | (ids[1::2]<<4)).tobytes() + codec.pack3(q))
    return codec.record(67,e,3,zlib.compress(scales.tobytes(),1),payload),int((ids!=old).sum())


@torch.inference_mode()
def run(mode="moments"):
    torch.set_num_threads(2)
    root = Path.home()/".cache/inferensmotor/mistral5-nano-release"
    model = ref.Model(ref.Store(root),json.loads((root/"params.json").read_bytes()))
    plan = json.loads(Path("bench/m5_stream_reserve_plan.json").read_bytes())
    policy = plan["policies"]["sensitivity"]
    pending = {}
    mixed = mode=="mixed"
    if mixed:
        from m5_stream_answer import guard
        from m5_stream_sweep_restore import restore, RESTORE
        guard(True)
        sweep = json.loads(Path("bench/m5_stream_sweep_calibration.json").read_bytes())
        if sweep["payload"]["sweep"]!=policy["payload_bytes"]:
            raise ValueError("sweep budget drift")
    inputs = []
    for key,digest in zip(("calibration","calchat"),[plan["calibration_ids_sha256"],*plan["additional_calibration_sha256"]],strict=True):
        folder = Path(".stream-lab")/key
        tokens = np.array(list(map(int,(folder/"ids.txt").read_text().split(","))),dtype="<i8")
        if hashlib.sha256(tokens.tobytes()).hexdigest()!=digest:
            raise ValueError("input drift")
        step, = replay.prepare(model,folder,tokens)
        inputs.append(step)
    x = inputs[0][2]
    sums = [{k:torch.zeros_like(step[2]) for k in ("baseline","candidate")} for step in inputs]
    records = {}
    for e in plan["selected"]:
        if e in policy["keep"]:
            continue
        if mixed:
            guard()
        def parts(suffix):
            return [model.s.raw(f"{replay.PRE}.experts.{e}.w{i}.weight"+suffix)[0] for i in (1,2)]
        packed = np.concatenate([a.reshape(-1,16) for a in parts("")])
        scales = np.concatenate([a.ravel() for a in parts("_scale")])
        original = model.s.expert(replay.PRE,e)
        pre = x@original[0].T
        hidden = ref.mxfp8_dynamic(model.relu2(pre))
        if mixed:
            base,changed = encode(packed,scales,e,x,hidden,sweep=True)
            control = sweep["records"][str(e)]["sweep"]
            if (len(base)!=control["bytes"] or changed!=control["changed"]
                    or hashlib.sha256(base).hexdigest()!=control["sha256"]):
                raise ValueError("sweep record drift")
            gain = codec.output_gain(pre,original[1],model.clamp)
            grams = [moments(a.numpy()) for a in (x,hidden)]
            blob,w1 = restore(base,packed,original,grams,gain,e)
        else:
            base = next(b for name,b in codec.encode(packed,scales,67,e) if name=="adaptive-all")
            blob,changed = encode(packed,scales,e,x,hidden,sweep=mode=="sweep")
            if len(blob)!=len(base) or hashlib.sha256(base).hexdigest()!=plan["records"][str(e)]["sha256"]:
                raise ValueError("budget or baseline drift")
        row = records[e] = dict(bytes=len(blob),sha256=hashlib.sha256(blob).hexdigest(),changed=changed)
        for name,data in (("baseline",base),("candidate",blob)):
            decoded = codec.decode(data,67,e)
            row[name] = []
            for i,(_,routes,z,weights) in enumerate(inputs):
                ix,slot = torch.where(routes==e)
                if len(ix):
                    error = (codec.forward(model,z[ix],decoded)-codec.forward(model,z[ix],original))*weights[ix,slot,None]
                    sums[i][name][ix] += error
                    row[name].append(float(error.double().square().sum()))
                else:
                    row[name].append(None)
        if mixed:
            if row["baseline"]!=control["candidate"]:
                raise ValueError("per-expert error drift")
            row.update(restored_w1=w1,restored_w2=RESTORE-w1)
            pending[e] = blob
        print(e,changed,flush=True)
    frozen = json.loads(Path("bench/m5_stream_restore_calibration.json").read_bytes())
    results = {}
    for name,group in zip(("calibration","calchat"),sums,strict=True):
        row = results[name] = {k:float(v.double().square().sum()) for k,v in group.items()}
        expected = sweep["errors"][name]["candidate"] if mixed else frozen[name]["adaptive-all"]
        if row["baseline"]!=expected:
            raise ValueError("control error drift")
    print(results)
    size = len(policy["keep"])*codec.ROW2 + sum(r["bytes"] for r in records.values())
    if size!=policy["payload_bytes"]+(24*RESTORE*7//2 if mixed else 0) or size>.85*32*codec.ROW2:
        raise ValueError("unexpected total payload")
    report = dict(errors=results,records={k:{mode:v} for k,v in records.items()},payload={mode:size})
    if mixed:
        report["plan_sha256"] = hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
        report["sweep_sha256"] = hashlib.sha256(json.dumps(sweep,sort_keys=True).encode()).hexdigest()
        report["improved_both"] = all(row["candidate"]<row["baseline"] for row in results.values())
        if report["improved_both"]:
            from m5_stream_records import save
            for expert,blob in pending.items():
                guard()
                save(blob,records[expert])
    return report


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",choices=("moments","sweep","mixed"),default="moments")
    mode = parser.parse_args().mode
    report = run(mode)
    with Path(f"bench/m5_stream_{mode}_calibration.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
