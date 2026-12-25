"""Capture calibration-only routes at both MoE blocks in a single CUDA prefill."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import torch

import check_m5_cuda_panel as gpu


class Trace(gpu.Model):
    def dump(self,name,x):
        super().dump(name,x)
        if name in ("sub65_moe_topk_ids","sub67_moe_topk_ids"):
            self.recorded_ids = x
        if name in ("sub65_moe_topk_weights","sub67_moe_topk_weights"):
            self.recorded_weights = x

    def moe(self,blk,y,shortcut):
        layer = blk["f"]
        if layer not in (65,67):
            return super().moe(blk,y,shortcut)
        pre = self.name(blk,"gate")[:-5]
        z = gpu.ref.mxfp8_dynamic(self.lin(shortcut,pre+".routed_expert_down_proj"))
        routed,shared = gpu.ref.Model.moe(self,blk,y,shortcut)
        self.activations[layer] = z,self.recorded_ids,self.recorded_weights
        if layer==67:
            raise gpu.PrefixReady
        return routed,shared


def run():
    store = gpu.Store({"records":{}})
    ids = gpu.load("calplus_ids")
    prior = set()
    for suite in ("calwide","breadth","dispatch","fare","transfer","confirm"):
        prior.update(gpu.load(suite+"_ids").values())
    if len(set(ids.values()))!=8 or prior.intersection(ids.values()):
        raise ValueError("calibration overlap")
    folder = gpu.LAB/"calplus"
    folder.mkdir(exist_ok=True)
    data = {}
    counts = {f:torch.zeros(512,dtype=torch.long) for f in (65,67)}
    for key,sha in ids.items():
        gpu.check()
        tokens = list(map(int,(gpu.LAB/key/"ids.txt").read_text().split(",")))
        if hashlib.sha256(struct.pack(f"<{len(tokens)}q",*tokens)).hexdigest()!=sha:
            raise ValueError("calibration drift")
        model = Trace(store,json.loads((gpu.ROOT/"params.json").read_bytes()))
        model.check = gpu.check
        model.activations = {}
        try:
            model.forward(tokens)
        except gpu.PrefixReady:
            model.state.clear()
        if set(model.activations)!={65,67} or store.used:
            raise ValueError("missing original activation")
        cache = {}
        for f,(z,r,w) in model.activations.items():
            if (not all(x.is_cuda for x in (z,r,w)) or z.shape!=(len(tokens),768)
                    or r.shape!=w.shape or r.shape!=(len(tokens),10) or r.dtype!=torch.int64
                    or z.dtype!=torch.float32 or w.dtype!=torch.float32
                    or not torch.isfinite(z).all() or not torch.isfinite(w).all()
                    or (r<0).any() or (r>=512).any() or (r.sort(1).values.diff(dim=1)<=0).any()):
                raise ValueError("invalid calibration trace")
            counts[f] += torch.bincount(r.flatten(),minlength=512)
            cache[f] = {}
            for tag,x in zip(("x","routes","weights"),(z,r,w),strict=True):
                buf = x.contiguous().cpu().numpy().tobytes()
                name = hashlib.sha256(buf).hexdigest()
                path = folder/(name+".bin")
                if not path.exists():
                    with path.open("xb") as file:
                        file.write(buf)
                if path.read_bytes()!=buf:
                    raise ValueError("corrupt trace")
                cache[f][tag] = name
        data[key] = dict(input_sha256=sha,positions=len(tokens),cache=cache)
        print(key,len(tokens),flush=True)
        del model
    return dict(device=torch.cuda.get_device_name(),cases=data,
                active={f:int((v>0).sum()) for f,v in counts.items()})


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        result = run()
    print(result["active"],flush=True)
    with Path("bench/m5_stream_cuda_calplus.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
