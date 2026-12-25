"""Preserve original W1 and assign lower precision to selected W2 input channels."""
import hashlib
import json
from pathlib import Path
import sys
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_ratepanel import Store, score, KEYS
from check_m5_cuda_gain import wide_data
from check_m5_cuda_jointrank import extra


class ChannelStore(Store):
    mask = None

    def expert(self,name,e):
        if not self.hybrid or name!=self.mixed_prefix or self.mask is None:
            return super().expert(name,e)
        self.used.add(e)
        result = []
        for j in range(2):
            key = f"{name}.experts.{e}.w{j+1}.weight"
            p = gpu.upload(self.raw(key)[0])
            scale = gpu.upload(self.raw(key+"_scale")[0]).int()
            codes = torch.stack((p&15,p>>4),dim=-1).reshape(len(p),-1,32).int()
            values = self.grid[codes]
            if j:
                quant = self.table[e,j][scale.unsqueeze(-1),codes]
                values = torch.where(self.mask[e].view(1,-1,32),quant,values)
            factor = torch.ldexp(torch.ones_like(scale,dtype=torch.float32),scale-127)
            result.append((values*factor.unsqueeze(-1)).flatten(1))
        return result


def fit(layer):
    store = ChannelStore(layer,penalty=.256)
    model = gpu.Model(store,json.loads((gpu.ROOT/"params.json").read_bytes()))
    model.check = gpu.check
    base = wide_data(gpu.load("reserve_plan"),True,"cal65" if layer==65 else "calwide")
    z,r,w = [torch.cat((a,b)) for a,b in zip(base,extra(layer),strict=True)]
    original = torch.zeros(len(z),10,768)
    hidden = torch.zeros(len(z),10,4096)
    err = torch.zeros(512,4096)
    prior = torch.zeros_like(err)
    for e in range(512):
        if e%8==0:
            gpu.check()
        ix,slot = torch.where(r==e)
        store.hybrid = False
        a,b = store.expert(store.mixed_prefix,e)
        store.hybrid = True
        _,q = store.expert(store.mixed_prefix,e)
        err[e] = (q-b).square().sum(0)
        prior[e] = a.square().sum(1).square()
        if len(ix):
            h = gpu.ref.mxfp8_dynamic(model.relu2(z[ix]@a.T))
            original[ix,slot] = (h@b.T)*w[ix,slot,None]
            hidden[ix,slot] = h*w[ix,slot,None]
    energy = original.double().sum(1).square().sum(1).clamp_min(1e-20)
    cost = torch.zeros(512,4096,dtype=torch.float64)
    cost.index_add_(0,r.flatten(),(hidden.double().square()/energy[:,None,None]).flatten(0,1))
    # Smooth absent channels with a half-visit prior proportional to W1 norm^4.
    cost += prior*(.5*cost.sum()/r.numel()/prior.sum()*512)
    cost *= err
    # Allocate by average per-channel bit gain for each expert. This is a
    # provisional estimate until actual masked histograms have been checked.
    price = (store.rate_price[:,1,None]/4096).expand_as(cost)
    exact = store.base_bits+store.rate_price.sum()
    need = exact+512*4096-store.target_bits*.835
    if not torch.isfinite(cost).all() or price.min()<=0 or price.sum()<need:
        raise ValueError("invalid W2 allocation")
    order = (cost/price).flatten().argsort(stable=True)
    total = price.flatten()[order].cumsum(0)
    count = int(torch.searchsorted(total,need))+1
    mask = torch.zeros_like(cost,dtype=torch.bool)
    mask.flatten()[order[:count]] = True
    store.mask = mask
    digest = hashlib.sha256(mask.cpu().numpy().tobytes()).hexdigest()
    store.sha = hashlib.sha256((store.sha+digest).encode()).hexdigest()
    store.plan = dict(layer=layer,channels=count,mask_sha256=digest,
                      estimated_saving_pct=float(100*(1-(exact+512*4096-total[count-1])/store.target_bits)),
                      risk_fraction=float(cost[mask].sum()/cost.sum()))
    print(store.plan,flush=True)
    store.used.clear()
    store.hybrid = False
    return store


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        early,late = fit(65),fit(67)
        for key in KEYS:
            path = Path("bench/m5_stream_cuda_ratechannel_"+key+".json")
            if path.exists():
                continue
            row = score(key,early,late)
            row["plans"] = [early.plan,late.plan]
            print(key,row["results"]["both"]["passed"],flush=True)
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
