"""Freeze original per-position, all-MoE routing for causal cache replay, calibration only."""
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
        if name.endswith("_moe_topk_ids"):
            self.all_ids[int(name[3:5])] = x

    def moe(self,blk,y,shortcut):
        out = gpu.ref.Model.moe(self,blk,y,shortcut)
        if blk["f"]==67:
            raise gpu.PrefixReady
        return out


def run():
    store = gpu.Store({"records":{}})
    params = json.loads((gpu.ROOT/"params.json").read_bytes())
    layers = [i for i,c in enumerate(params["hybrid_layer_pattern"]) if c=="E"]
    folder = gpu.LAB/"allroutes"
    folder.mkdir(exist_ok=True)
    data = {}
    print("layers",layers,flush=True)
    for suite in ("calwide","calplus"):
        for key,sha in gpu.load(suite+"_ids").items():
            gpu.check()
            ids = list(map(int,(gpu.LAB/key/"ids.txt").read_text().split(",")))
            if hashlib.sha256(struct.pack(f"<{len(ids)}q",*ids)).hexdigest()!=sha:
                raise ValueError("input drift")
            model = Trace(store,params)
            model.check = gpu.check
            model.all_ids = {}
            try:
                model.forward(ids)
            except gpu.PrefixReady:
                model.state.clear()
            if list(model.all_ids)!=layers or store.used:
                raise ValueError("layer coverage")
            for f in (65,67):
                if suite=="calwide":
                    tag = "cuda_cal65" if f==65 else "cuda_calwide"
                    old = gpu.load(tag)["cases"][key]["cache"]
                else:
                    old = gpu.load("cuda_calplus")["cases"][key]["cache"][str(f)]
                raw = model.all_ids[f].contiguous().cpu().numpy().tobytes()
                if hashlib.sha256(raw).hexdigest()!=old["routes"]:
                    raise ValueError("original route drift")
            routes = torch.stack(list(model.all_ids.values()),dim=1)
            if (not routes.is_cuda or routes.shape!=(len(ids),len(layers),10) or (routes<0).any()
                    or (routes>=512).any() or (routes.sort(2).values.diff(dim=2)<=0).any()):
                raise ValueError("invalid trace")
            raw = routes.short().contiguous().cpu().numpy().tobytes()
            name = hashlib.sha256(raw).hexdigest()
            path = folder/(name+".bin")
            if not path.exists():
                with path.open("xb") as f:
                    f.write(raw)
            if path.read_bytes()!=raw:
                raise ValueError("trace persistence")
            data[key] = dict(input_sha256=sha,positions=len(ids),routes=name)
            print(key,len(ids),flush=True)
            del model
    return dict(device=torch.cuda.get_device_name(),layers=layers,cases=data)


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        result = run()
    with Path("bench/m5_stream_cuda_allroutes.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
