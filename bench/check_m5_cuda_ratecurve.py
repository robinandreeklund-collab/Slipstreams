"""Scale-conditioned symmetric reconstruction options, empirical ideal rates. No serialization or quality claim."""
import json
from pathlib import Path
import sys
import torch

import check_m5_cuda_panel as gpu


def bits(hist):
    x = hist.double()
    return (x*(x.sum(-1,keepdim=True).clamp_min(1).log2()-x.clamp_min(1).log2())).sum(-1)


def collect(store,layer):
    stats = []
    for e in range(512):
        if e%8==0:
            gpu.check()
        names = [f"layers.{layer-1}.experts.{e}.w{k}.weight" for k in (1,2)]
        codes,scales = [torch.stack([gpu.upload(store.raw(name+s)[0]).flatten() for name in names])
                        for s in ("","_scale")]
        if (not codes.is_cuda or codes.dtype!=torch.uint8 or codes.shape!=(2,1572864)
                or scales.dtype!=torch.uint8 or scales.shape!=(2,98304)):
            raise ValueError("unexpected MXFP4 shape")
        def hist(x,n):
            x = x.reshape(2,-1).long()
            h = torch.zeros(2,n,dtype=torch.int32)
            return h.scatter_add_(1,x,torch.ones_like(x,dtype=torch.int32))
        base = scales.int()[:,:,None]*16
        groups = codes.view(2,-1,16)
        joint = hist(base+(groups&15),4096)+hist(base+(groups>>4),4096)
        joint = joint.reshape(2,256,16)
        stats.append(joint)
    return torch.stack(stats)


def run(store,layer,build=False,protect=False,penalty=.064):
    hist = collect(store,layer)
    # Merge +/-zero, preserve zero. Enumerate all contiguous partitions of
    # positive MXFP4 levels, with symmetric negative reconstruction.
    mag = hist[:,:,:,:8]+hist[:,:,:,8:]
    scale_counts = mag.sum(-1)
    if (scale_counts%32).any():
        raise ValueError("block shape")
    scale_rate = bits(scale_counts/32).sum()
    ids = torch.where(scale_counts>0)
    h = mag[ids].double()
    levels = store.grid[:8].double()
    factors = torch.exp2((ids[2].double()-127)*2)
    if not torch.isfinite(factors).all():
        raise ValueError("invalid exponent")
    mask = torch.arange(64)[:,None]
    cuts = ((mask>>torch.arange(6))&1).cumsum(1)
    group = torch.cat([torch.zeros_like(mask),cuts],dim=1)
    select = (group[:,:,None]==torch.arange(7)).double()
    pos = h[:,1:]
    mass = torch.einsum("ni,kij->nkj",pos,select)
    sums = torch.einsum("ni,kij->nkj",pos*levels[1:],select)
    centers = (sums/mass.clamp_min(1)).half().double()
    energy = (pos*levels[1:].square()).sum(1)
    sse = (energy[:,None]+(centers*(mass*centers-2*sums)).sum(2)).clamp_min(0)*factors[:,None]
    rates = bits(torch.cat([h[:,0,None,None].expand(-1,64,1),mass],dim=2))+pos.sum(1)[:,None]
    if not (sse[:,63]==0).all():
        raise ValueError("identity partition")
    total = (energy*factors).sum()
    # Charge 16 bytes per live scale/projection/expert plus 64 bytes/expert.
    overhead = (16*len(h)+64*512)*8
    target = 3203072*512*8
    rows = torch.arange(len(h))
    frontier = []
    for lam in (0.,.001,.002,.004,.008,.016,.032,.064,.128,.256,.512):
        gpu.check()
        chosen = (sse/total+lam*rates/target).argmin(1)
        if build and lam==penalty:
            store.rate_price = torch.zeros(512,2,dtype=torch.float64)
            store.rate_price.index_put_((ids[0],ids[1]),rates[:,63]-rates[rows,chosen],accumulate=True)
            store.base_bits = rates[rows,chosen].sum()+scale_rate+overhead
            store.target_bits = target
            if protect:
                from check_m5_cuda_globalcache import traces
                layer_index = gpu.load("cuda_allroutes")["layers"].index(layer)
                routes = torch.cat(traces("calwide"))[:,layer_index]%512
                calls = torch.bincount(routes.flatten().long(),minlength=512)
                order = calls.argsort(descending=True,stable=True)
                price = torch.zeros(512,dtype=torch.float64)
                price.scatter_add_(0,ids[0],rates[:,63]-rates[rows,chosen])
                remaining = target*.835-scale_rate-overhead-rates[rows,chosen].sum()
                if remaining<=0 or price.min() < -1e-5:
                    raise ValueError("invalid protection budget")
                keep = order[price[order].cumsum(0)<=remaining]
                chosen[torch.isin(ids[0],keep)] = 63
                saved = 100*(1-(rates[rows,chosen].sum()+scale_rate+overhead)/target)
                if saved<16.5 or not len(keep):
                    raise ValueError("protection overflow")
                store.plan = dict(layer=layer,ideal_saved_pct=float(saved),keep=keep.tolist(),
                                  calls=int(calls[keep].sum()),total=int(calls.sum()))
                print(layer,len(keep),float(saved),flush=True)
            values = centers[rows,chosen].gather(1,group[chosen])
            values = torch.nn.functional.pad(values,(1,0))
            err = ((values-levels).square()*h*factors[:,None]).sum()
            if not torch.allclose(err,sse[rows,chosen].sum(),rtol=1e-8):
                raise ValueError("lookup distortion mismatch")
            table = torch.zeros((512,2,256,16),dtype=torch.float32)
            table[ids] = torch.cat((values,-values),dim=1).float()
            return table
        cost = (rates[rows,chosen].sum()+scale_rate+overhead)/target
        frontier.append(dict(lam=lam,ideal_saving_pct=float(100*(1-cost)),
            relative_l2=float((sse[rows,chosen].sum()/total).sqrt())))
    print(layer,frontier,flush=True)
    return dict(frontier=frontier,live_scale_contexts=len(h),estimated_metadata_bytes=overhead//8)


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.device("cuda"):
        store = gpu.Store({"records":{}})
        result = dict(device=torch.cuda.get_device_name(),layers={k:run(store,k) for k in (67,65)})
    with Path("bench/m5_stream_cuda_ratecurve.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
