"""CUDA calibration only. One signed gain byte per mixed W2 row in fixed expert order."""
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_panel import replay, ref, codec


def inputs(store, key, digest, layer=67):
    ids = list(map(int,(gpu.LAB/key/"ids.txt").read_text().split(",")))
    if hashlib.sha256(np.asarray(ids,dtype="<i8").tobytes()).hexdigest()!=digest:
        raise ValueError("calibration identity")
    model = gpu.Model(store,json.loads((gpu.ROOT/"params.json").read_bytes()))
    model.stop_at = layer
    model.check = gpu.check
    store.hybrid = False
    try:
        model.forward(ids)
    except gpu.PrefixReady:
        model.state.clear()
    else:
        raise ValueError("missing branch")
    pre = model.name(model.inputs[0], 'gate')[:-5]
    if pre!=f'layers.{layer-1}':
        raise ValueError('expert prefix')
    x = model.inputs[2]
    score = torch.sigmoid(x @ model.vec(pre+".gate.weight").T)
    routes = torch.argsort(score+model.vec(pre+".router_biases"),descending=True,stable=True)[:,:10]
    weights = score.gather(1,routes)
    weights = weights/weights.sum(-1,keepdim=True)*model.p["moe"]["routed_scale"]
    z = ref.mxfp8_dynamic(model.lin(x,pre+".routed_expert_down_proj"))
    model.wcache.clear()
    return model,z,routes,weights


def fit(y, target):
    # Regularize toward unity. Use all training activations, no calchat/eval labels.
    y = y.double()
    energy = y.square().sum(0)
    ridge = energy.mean()*.25
    delta = (y*(target.double()-y)).sum(0)/(energy+ridge).clamp_min(1e-20)
    return (1024*delta).round().clamp(-127,127).to(torch.int8)


def grouped(model, z, mixed, target, joint=False, importance=None):
    # Project residuals onto the contribution from each group of eight W2 columns.
    # Compute group energies via two tiny Gram matrices instead of materializing
    # a [tokens, groups, output] tensor.
    h = ref.mxfp8_dynamic(model.relu2(z @ mixed[0].T)).double()
    w = mixed[1].double()
    residual = target.double() - h @ w.T
    if importance is not None:
        root = importance.double().sqrt()[:,None]
        h = h*root
        residual = residual*root
    numer = ((residual @ w)*h).sum(0).reshape(-1,8).sum(1)
    if joint:
        # The design column for a group is the sum of h_i outer w_i.
        # Pairwise Frobenius products reduce to two small GEMMs.
        gram_full = (h.T @ h)*(w.T @ w)
        gram_groups = gram_full.reshape(512,8,512,8).sum((1,3))
        diag = gram_groups.diagonal()
        diag.add_(diag.mean()*.25)
        factor,info = torch.linalg.cholesky_ex(gram_groups)
        if int(info):
            raise ValueError("group Gram is not positive definite")
        delta = torch.cholesky_solve(numer[:,None],factor).flatten()
        if not delta.is_cuda or not torch.isfinite(delta).all():
            raise ValueError("invalid CUDA joint correction")
        if not torch.allclose(gram_groups@delta,numer,atol=1e-8,rtol=1e-7):
            raise ValueError("joint residual")
        return (1024*delta).round().clamp(-127,127).to(torch.int8)
    def gram(x):
        blocks = x.reshape(len(x),-1,8).transpose(0,1)
        return blocks.transpose(1,2) @ blocks
    energy = (gram(h)*gram(w)).sum((1,2))
    denom = energy + energy.mean()*.25
    return (1024*numer/denom.clamp_min(1e-20)).round().clamp(-127,127).to(torch.int8)


def unpack_ternary(row):
    # 64 scale bytes + 820 bytes holding 4096 trits and four zero pads.
    if row.shape!=(884,) or row.dtype!=torch.uint8 or not row.is_cuda:
        raise ValueError("ternary record shape")
    codes = row[64:].int()
    if (codes>=243).any() or codes[-1]>=3:
        raise ValueError("invalid base-3 digits")
    powers = torch.tensor([1,3,9,27,81],device=row.device)
    signs = ((codes[:,None]//powers)%3).flatten()[:4096]-1
    return (signs*row[:64].int().repeat_interleave(64)).float()


def ternary(model,z,mixed,target):
    # Optimize the diagonal quadratic over all 256 scales for each group.
    h = ref.mxfp8_dynamic(model.relu2(z @ mixed[0].T)).double()
    w = mixed[1].double()
    residual = target.double()-h @ w.T
    numer = ((residual @ w)*h).sum(0).reshape(64,64)
    energy = (h.square().sum(0)*w.square().sum(0)).reshape(64,64)
    denom = energy + energy.mean()*.25
    scale = torch.arange(256,device=h.device,dtype=torch.float64)/1024
    s = scale[:,None,None]
    benefit = (2*s*numer.abs()-s.square()*denom).clamp_min(0).sum(2)
    best = benefit.argmax(0)
    signs = numer.sign()*(2*numer.abs()>scale[best,None]*denom)
    digits = torch.nn.functional.pad(signs.int().flatten()+1,(0,4))
    codes = (digits.reshape(-1,5)*torch.tensor([1,3,9,27,81],device=h.device)).sum(1)
    row = torch.cat((best,codes)).to(torch.uint8)
    if not torch.equal(unpack_ternary(row),(signs*best[:,None]).flatten().float()):
        raise ValueError("ternary roundtrip drift")
    return row


def wide_data(plan, include_headers=False, trace="calwide"):
    data = gpu.load("cuda_"+trace)
    ids = gpu.load("calwide_ids")
    columns = [[],[],[]]
    if set(data["cases"])!=set(ids) or data["device"]!=torch.cuda.get_device_name():
        raise ValueError("calibration traces")
    for key,digest in ids.items():
        row = data["cases"][key]
        if row["input_sha256"]!=digest:
            raise ValueError("calibration input")
        for parts,(tag,width,dtype) in zip(columns,(("x",768,"<f4"),("routes",10,"<i8"),("weights",10,"<f4")),strict=True):
            sha = row["cache"][tag]
            raw = (gpu.LAB/trace/(sha+".bin")).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=sha:
                raise ValueError("activation drift")
            x = gpu.upload(np.frombuffer(raw,dtype=dtype).reshape(row["positions"],width))
            parts.append(x if include_headers else x[len(plan["header"]["tokens"]):-1])
    return tuple(torch.cat(parts) for parts in columns)


def run(groups=False,trits=False,joint=False,wide=False):
    manifest = gpu.load("mixed_calibration")
    plan = gpu.load("reserve_plan")
    digest = hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    if digest!=gpu.load("cuda_direct")["manifest_sha256"]:
        raise ValueError("mixed identity")
    store = gpu.Store(manifest)
    traces = {k:inputs(store,k,h) for k,h in zip(("calibration","calchat"),
              [plan["calibration_ids_sha256"],*plan["additional_calibration_sha256"]],strict=True)}
    errors = {k:{m:torch.zeros_like(x[1]) for m in ("mixed","gain")} for k,x in traces.items()}
    if wide:
        extra = wide_data(plan)
        train = tuple(torch.cat([a,b]) for a,b in zip(traces["calibration"][1:],extra,strict=True))
    codes = []
    order = sorted(map(int,store.records))
    for e in order:
        gpu.check()
        store.hybrid = False
        original = store.expert(replay.PRE,e)
        store.hybrid = True
        mixed = store.expert(replay.PRE,e)
        model,z,_,_ = traces["calibration"]
        importance = None
        if wide:
            z,routes,weights = train
            # Half the mass is a uniform prior, half follows squared routing weights.
            mass = (weights.square()*(routes==e)).sum(1)
            importance = .5+.5*mass/mass.mean().clamp_min(1e-20)
        target = codec.forward(model,z,original)
        if trits:
            q = ternary(model,z,mixed,target)
            factors = unpack_ternary(q)[None,:]
        else:
            q = grouped(model,z,mixed,target,joint,importance) if groups else fit(codec.forward(model,z,mixed),target)
            factors = q.float().repeat_interleave(8)[None,:] if groups else q.float()[:,None]
        codes.append(q)
        gain = (mixed[0],mixed[1]*(1+factors/1024))
        for key,(model,z,routes,weights) in traces.items():
            ix,slot = torch.where(routes==e)
            if not len(ix):
                continue
            base = codec.forward(model,z[ix],original)
            for name,w in (("mixed",mixed),("gain",gain)):
                errors[key][name][ix] += (codec.forward(model,z[ix],w)-base)*weights[ix,slot,None]
    packed = torch.stack(codes)
    if packed.shape!=(24,884 if trits else 512 if groups else 768) or store.used!=set(order):
        raise ValueError("missing expert")
    size = manifest["payload"]["mixed"]+packed.numel()
    if size>32*codec.ROW2*.85:
        raise ValueError("byte budget")
    stats = {k:{m:float(v.double().square().sum()) for m,v in group.items()} for k,group in errors.items()}
    if groups or trits:
        old = gpu.load("cuda_gain")
        if any(stats[k]["mixed"]!=old["errors"][k]["mixed"] for k in stats):
            raise ValueError("CUDA matched baseline drift")
    passed = all(row["gain"]<row["mixed"] for row in stats.values())
    blob = packed.cpu().numpy().tobytes()
    sha = hashlib.sha256(blob).hexdigest()
    if passed:
        path = gpu.LAB/(sha+".gain")
        if not path.exists():
            with path.open("xb") as f:
                f.write(blob)
        if path.read_bytes()!=blob:
            raise ValueError("gain cache drift")
    return dict(manifest_sha256=digest,scale=1024,order=order,payload_bytes=size,
                gain_sha256=sha,errors=stats,passed=passed,device=torch.cuda.get_device_name())


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        joint = sys.argv[2:]==["joint"]
        wide = sys.argv[2:]==["wide"]
        groups = wide or joint or sys.argv[2:]==["groups"]
        trits = sys.argv[2:]==["ternary"]
        result = run(groups,trits,joint,wide)
        if wide:
            result["fit"] = "wide_routed"
            result["trace_sha256"] = hashlib.sha256(json.dumps(gpu.load("cuda_calwide"),sort_keys=True).encode()).hexdigest()
        if trits:
            result["layout"] = "w2_ternary64"
        if joint:
            result["fit"] = "joint_ridge"
        if groups:
            result["layout"] = "w2_column_groups8"
    print(result["errors"],result["passed"],flush=True)
    name = "widegain" if wide else "jointgain" if joint else "tritgain" if trits else "groupgain" if groups else "gain"
    with Path(f"bench/m5_stream_cuda_{name}.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
