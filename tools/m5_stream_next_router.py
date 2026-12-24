"""Measure whether a sublayer 65 intervention changes the next router at 67."""
import json
from pathlib import Path

import numpy as np
import torch

import m5_ref as ref
import m5_stream_pilot as codec
from m5_stream_suffix import read


def routing_delta(a,b):
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 10:
        raise ValueError("route shape")
    overlap = (a[:,:,None]==b[:,None,:]).any(2).sum(1)
    return dict(set_changes=int((overlap<10).sum()), slots_replaced=int((10-overlap).sum()),
                top1_changes=int((a[:,0]!=b[:,0]).sum()),
                rank_changes=int((a!=b).any(1).sum()))


class Probe(ref.Store):
    def __init__(self,release,selected):
        super().__init__(release)
        self.selected = set(selected)
        self.cache = {}
        self.mode = "original"

    def expert(self,prefix,e):
        if prefix=="layers.66":
            return super().expert(prefix,e)
        if prefix!="layers.64":
            raise ValueError("unexpected layer")
        if e not in self.selected or self.mode=="original":
            return super().expert(prefix,e)
        if e not in self.cache:
            def parts(suffix):
                return [self.raw(f"{prefix}.experts.{e}.w{i}.weight"+suffix)[0] for i in (1,2)]
            packed = np.concatenate([r.reshape(-1,16) for r in parts("")])
            scales = np.concatenate([r.ravel() for r in parts("_scale")])
            self.cache[e] = {m:codec.decode(blob,65,e) for m,blob in codec.encode(packed,scales,65,e)
                             if m in ("lossless","adaptive-all")}
        return self.cache[e][self.mode]


def shortcut(model,streams,layer):
    prefix = f"layers.{layer}"
    x = model.read_norm(streams,prefix+".shortcut_moe_reader.read_logit",
                        prefix+".shortcut_moe_pre_norm.weight")
    logits = x @ model.vec(prefix+".gate.weight").T
    keys = logits.sigmoid()+model.vec(prefix+".router_biases")
    ids = torch.argsort(keys,dim=-1,descending=True,stable=True)[:,:10]
    return x,ids,keys,logits.sigmoid()


def boundary(base,candidate,exposed):
    _,a,ka,sa = base
    _,b,kb,sb = candidate
    # If the largest perturbation is below half the original gap,
    # no excluded expert can overtake a selected expert.
    top = ka.topk(11,dim=1).values
    gap = top[:,9]-top[:,10]
    bound = 2*(ka-kb).abs().amax(1)
    certified = gap > bound
    switched = (a.sort(1).values != b.sort(1).values).any(1)
    if (switched & (certified | ~exposed)).any():
        raise ValueError("inconsistent routing change")
    def weights(ids,scores):
        picked = scores.gather(1,ids)
        return torch.zeros_like(scores).scatter(1,ids,picked/picked.sum(1,keepdim=True))
    tv = (weights(a,sa)-weights(b,sb)).abs().sum(1)/2
    if not torch.isfinite(tv).all() or (tv[~exposed]!=0).any():
        raise ValueError("invalid routing weights")
    return dict(certified_exposed=int((certified & exposed).sum()),
                total_variation_sum=float(tv.double().sum()),max_total_variation=float(tv.max()),
                switch_variation_sum=float(tv[switched].double().sum()))


@torch.inference_mode()
def run(observer=None):
    torch.set_num_threads(2)
    root = Path.home()/".cache/inferensmotor"
    release = root/"mistral5-nano-release"
    archive = root/"mistral5-ref-out"
    freq = np.bincount(np.load(archive/"meng/sub65_moe_topk_ids.npy").ravel(),minlength=512)
    chosen = np.argsort(-freq,kind="stable")[8:32].tolist()
    store = Probe(release,chosen)
    model = ref.Model(store,json.loads((release/"params.json").read_bytes()),keep_weights=True)
    block, = [b for b in model.blocks if b["f"]==65]
    conn = model.name(block,"ffn_connection.reader.read_logit")[:-len(".reader.read_logit")]
    cases = {}
    for case in ("f1","f2","f3","f4"):
        d = archive/case
        # Both routers use the previous block output, before the next mixer.
        x,ids,_,_ = shortcut(model,read(d,"sub63_gdp_streams"),64)
        if not torch.equal(ids,read(d,"sub65_moe_topk_ids")):
            raise ValueError("upstream routing drift")
        streams = read(d,"sub64_attn_streams")
        y = read(d,"sub65_moe_in")
        outputs = {}
        for mode in ("original","lossless","adaptive-all"):
            store.mode = mode
            routed,shared = model.moe(block,y,x)
            outputs[mode] = model.write(streams,routed+shared,conn)
        if not torch.equal(outputs["lossless"],outputs["original"]):
            raise ValueError("lossless stream drift")
        touched = np.isin(ids.numpy(),chosen)
        changed = (outputs["adaptive-all"]!=outputs["original"]).flatten(1).any(1)
        if (changed.numpy() & ~touched.any(1)).any():
            raise ValueError("unexposed position changed")
        base = shortcut(model,outputs["original"],66)
        candidate = shortcut(model,outputs["adaptive-all"],66)
        _,recorded,_,_ = shortcut(model,read(d,"sub65_moe_streams"),66)
        if not torch.equal(recorded,read(d,"sub67_moe_topk_ids")):
            raise ValueError("archived route mismatch")
        cases[case] = dict(positions=len(ids),calls=int(touched.sum()),exposed=int(touched.any(1).sum()),
                           changed_streams=int(changed.sum()),archive_drift=routing_delta(recorded,base[1]),
                           intervention=routing_delta(base[1],candidate[1]),
                           boundary=boundary(base,candidate,torch.from_numpy(touched.any(1))))
        if observer is not None:
            observer(model,d,outputs,base,candidate)
        print(case,cases[case],flush=True)
    if not store.cache:
        raise ValueError("no exposure")
    return dict(compressed=chosen,active=sorted(store.cache),cases=cases)


if __name__=="__main__":
    report = run()
    with Path("bench/m5_stream_next_router.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
