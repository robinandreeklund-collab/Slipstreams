"""CUDA empirical entropy by projection and expert. No serialization or quality claim."""
import json
from pathlib import Path
import sys
import torch

import check_m5_cuda_panel as gpu


def bits(hist):
    x = hist.double()
    return (x*(x.sum(-1,keepdim=True).clamp_min(1).log2()-x.clamp_min(1).log2())).sum(-1)


def inspect(store,layer):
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
        pairs = hist(codes,256).reshape(2,16,16)
        symbol = pairs.sum(1)+pairs.sum(2)
        scale_hist = hist(scales,256)
        scale_bits = bits(scale_hist)
        base = scales.int()[:,:,None]*16
        groups = codes.view(2,-1,16)
        joint = hist(base+(groups&15),4096)+hist(base+(groups>>4),4096)
        joint = joint.reshape(2,256,16)
        folded = joint.clone()
        folded[:,:,0] += folded[:,:,8]
        folded[:,:,8] = 0
        stats.append(torch.stack([scale_bits,bits(symbol),bits(pairs.flatten(1)),
                                  bits(joint).sum(1),bits(folded).sum(1),
                                  symbol[:,8].double(),(joint.sum(1)!=symbol).any(1).double(),
                                  (joint.sum(2)!=scale_hist*32).any(1).double()],dim=1))
    totals = torch.stack(stats).sum(0)
    if not torch.isfinite(totals).all() or totals[:,6:].any():
        raise ValueError("histogram control")
    result = {}
    for i,name in enumerate(("w1","w2","both")):
        x = totals[i] if i<2 else totals.sum(0)
        count = 512*3145728*(2 if i==2 else 1)
        rates = (x[1:5]+x[0])/count
        result[name] = dict(weights=count,negative_zero_fraction=float(x[5]/count),
            scale_bits_per_block=float(x[0]*32/count),
            bits_per_weight=dict(zip(("symbol","byte_pair","scale_conditioned","fold_signed_zero"),rates.tolist())),
            ideal_saving_vs_row2_pct=((1-rates/(3203072*8/6291456))*100).tolist())
    print(layer,result["both"],flush=True)
    return result


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.device("cuda"):
        store = gpu.Store({"records":{}})
        result = dict(device=torch.cuda.get_device_name(),layers={k:inspect(store,k) for k in (67,65)})
    with Path("bench/m5_stream_cuda_entropy.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
