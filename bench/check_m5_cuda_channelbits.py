"""Audit masked symbol histograms; rates are ideal, not serialized file sizes."""
import json
from pathlib import Path
import sys
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_ratechannel import fit
from check_m5_cuda_ratecurve import bits


def audit(layer):
    store = fit(layer)
    if store.sha!=gpu.load("cuda_ratechannel_sv")["table"+str(layer)]:
        raise ValueError("non-reproducible channel mask")
    totals = []
    for e in range(512):
        if e%8==0:
            gpu.check()
        for j in (0,1):
            key = f"{store.mixed_prefix}.experts.{e}.w{j+1}.weight"
            p = gpu.upload(store.raw(key)[0])
            scale = gpu.upload(store.raw(key+"_scale")[0]).int()
            codes = torch.stack((p&15,p>>4),dim=-1).reshape(len(p),-1,32).int()
            # Exact magnitude except at selected W2 columns. Merge symbols
            # with identical reconstructed magnitudes within each context.
            mag = codes&7
            ctx = scale.unsqueeze(-1)*2
            if j:
                mask = store.mask[e].view(1,-1,32)
                centers = store.table[e,j,:,:8]
                remap = (centers[:,:,None]==centers[:,None,:]).int().argmax(2).int()
                merged = remap[scale.unsqueeze(-1),mag]
                mag = torch.where(mask,merged,mag)
                ctx = ctx+mask.int()
            symbols = (8*ctx+mag).flatten().long()
            hist = torch.zeros(512*8,dtype=torch.int32)
            hist.scatter_add_(0,symbols,torch.ones_like(symbols,dtype=torch.int32))
            hist = hist.reshape(512,8)
            scales = torch.zeros(256,dtype=torch.int32)
            scales.scatter_add_(0,scale.flatten().long(),torch.ones_like(scale.flatten()))
            totals.append(torch.stack([bits(scales),bits(hist).sum(),hist[:,1:].sum().double(),
                       (hist.sum(1)>0).sum().double(),(hist.reshape(256,16).sum(1)!=32*scales).sum().double(),
                       (hist.sum()!=3145728).double()]))
    x = torch.stack(totals).sum(0)
    if x[4:].any() or not torch.isfinite(x).all():
        raise ValueError("missing symbols")
    # Charge mask and model estimates, not an actual coded stream.
    metadata = 512*(512+64)+int(x[3])*32
    saved = float(100*(1-(x[:3].sum()+8*metadata)/store.target_bits))
    return dict(layer=layer,ideal_saved_pct=saved,metadata_estimate_bytes=metadata,
                contexts=int(x[3]),mask_sha256=store.plan["mask_sha256"])


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        result = [audit(layer) for layer in (65,67)]
    print(result,flush=True)
    with Path("bench/m5_stream_cuda_channelbits.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
