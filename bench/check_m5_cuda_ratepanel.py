"""CUDA score of scale-conditioned dictionaries before building an entropy coder."""
import hashlib
import json
from pathlib import Path
import sys
import torch

import check_m5_cuda_panel as gpu
import m5_cuda_prefix as prefix
from check_m5_cuda_pairpanel import Pair
from check_m5_cuda_ratecurve import run
from report_m5_cuda_panel import KEYS


class Store(gpu.Store):
    def __init__(self,layer,protect=False,penalty=.064):
        super().__init__({"records":{}})
        self.mixed_prefix = f"layers.{layer-1}"
        self.table = run(self,layer,build=True,protect=protect,penalty=penalty)
        self.sha = hashlib.sha256(self.table.cpu().numpy().tobytes()).hexdigest()

    def expert(self,name,e):
        if not self.hybrid or name!=self.mixed_prefix:
            return super().expert(name,e)
        self.used.add(e)
        result = []
        for j in range(2):
            key = f"{name}.experts.{e}.w{j+1}.weight"
            p = gpu.upload(self.raw(key)[0])
            scale = gpu.upload(self.raw(key+"_scale")[0]).int()
            codes = torch.stack((p&15,p>>4),dim=-1).reshape(len(p),-1,32)
            values = self.table[e,j][scale.unsqueeze(-1),codes.int()]
            factor = torch.ldexp(torch.ones_like(scale,dtype=torch.float32),scale-127)
            result.append((values*factor.unsqueeze(-1)).flatten(1))
        return result


def score(key,early,late):
    gpu.check()
    old = gpu.load("cuda_panel_"+key)
    gpu.store = early
    ids,sha = gpu.fixture(key)
    early.hybrid = False
    m = Pair(early,json.loads((gpu.ROOT/"params.json").read_bytes()))
    m.check = gpu.check
    if not prefix.read(m,key,sha,65,len(ids)):
        raise ValueError("missing verified prefix")
    m.at65 = m.inputs
    r = m.advance65(early,late,False)
    a,u = m.branch(False)
    late.used.clear()
    c,v = m.branch(True)
    if set(v.flatten().tolist())!=late.used:
        raise ValueError("late exposure")
    s = m.advance65(early,late,True)
    if set(s.flatten().tolist())!=early.used:
        raise ValueError("early exposure")
    b,w = m.branch(False)
    late.used.clear()
    d,t = m.branch(True)
    if (set(t.flatten().tolist())!=late.used or not torch.equal(r,s) or not torch.equal(u,v)
            or not torch.equal(w,t) or torch.bincount(u.flatten(),minlength=512).tolist()!=old["route_counts"]):
        raise ValueError("routing mismatch")
    shared = (u[:,:,None]==w[:,None,:]).any(2).sum(1)
    results = {}
    for tag,x in (("only65",b),("only67",c),("both",d)):
        gpu.check()
        row = gpu.score(late,torch.stack((a,x)),ids)
        if row["reference_nll"]!=old["reference_nll"]:
            raise ValueError("reference mismatch")
        row["passed"] = row["first_equal"] and row["kl"]<=.01 and row["ppl_pct"]<=.5
        results[tag] = row
    return dict(task=key,input_sha256=sha,positions=len(ids),device=torch.cuda.get_device_name(),
                table65=early.sha,table67=late.sha,switched=int((shared<10).sum()),results=results)


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        hot = sys.argv[2:]==["hot"]
        tag = "ratehot" if hot else "ratepanel"
        early,late = Store(65,hot),Store(67,hot)
        for key in KEYS:
            path = Path("bench/m5_stream_cuda_"+tag+"_"+key+".json")
            if path.exists():
                continue
            row = score(key,early,late)
            if hot:
                row["plans"] = [early.plan,late.plan]
            print(key,row["results"]["both"],flush=True)
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
