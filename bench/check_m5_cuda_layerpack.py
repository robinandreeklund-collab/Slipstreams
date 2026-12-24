"""Single-layer engineering pilot: CUDA dictionary fitting, bit packing and exact decode checks.
This weights-only baseline is not the activation-calibrated 24-expert variant.
"""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import zlib

import numpy as np
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_mixed import RESTORE

codec = gpu.codec


def adaptive(codes,levels):
    hist = torch.zeros(len(codes),16)
    hist.scatter_add_(1,codes.long(),torch.ones_like(codes,dtype=torch.float32))
    sample = hist[::13]
    seed = torch.Generator(device="cuda").manual_seed(42)
    books = levels[torch.randint(16,(16,8),generator=seed)].sort(1).values
    books[0] = gpu.upload(codec.BOOK).sort().values
    for step in range(10):
        costs,nearest = (books[:,:,None]-levels).square().min(1)
        if step==9:
            break
        which = (sample@costs.T).argmin(1)
        counts = torch.zeros(16,16)
        counts.index_add_(0,which,sample)
        mass = counts[:,None,:]*(nearest[:,None,:]==torch.arange(8)[None,:,None])
        total = mass.sum(2)
        fallback = levels[(counts*costs).argmax(1)]
        books = torch.where(total>0,(mass*levels).sum(2)/total.clamp_min(1),fallback[:,None]).half().float()
    sel = (hist@costs.T).argmin(1)
    q = nearest[sel[:,None],codes.int()]
    return books,sel,q


def encode(store,e,fit=None,layer=67,refine=None,narrow=False):
    names = [f"layers.{layer-1}.experts.{e}.w{k}.weight" for k in (1,2)]
    parts = [torch.cat([gpu.upload(store.raw(name+s)[0]).flatten() for name in names])
             for s in ("","_scale")]
    raw,scales = parts
    codes = torch.stack((raw&15,raw>>4),dim=-1).reshape(-1,32)
    books,sel,q = adaptive(codes,store.grid)
    original = store.grid[codes.int()]
    factors = torch.ldexp(torch.ones(len(scales)),scales.int()-127)[:,None]
    if fit is not None:
        sel,q,loss = fit(codes,books,original,factors)
    decoded = books[sel[:,None],q]
    if fit is None:
        loss = ((original-decoded)*factors).square().sum(1)
    mask = torch.ones(len(codes),dtype=torch.bool)
    if not narrow:
        mask[loss.argsort(descending=True,stable=True)[:RESTORE]] = False
    if refine is not None:
        q = refine(books,sel,q,mask,original,factors)
        decoded = books[sel[:,None],q]
    expected = torch.where(mask[:,None],decoded,original)*factors
    if not torch.isfinite(expected).all():
        raise ValueError("nonfinite weights")
    bitmap = (mask.reshape(-1,8).int()<<torch.arange(7,-1,-1)).sum(1)
    ids = sel[mask]
    selectors = ids[::2] | (ids[1::2]<<4)
    words = (q[mask].reshape(-1,8)<<torch.arange(0,24,3)).sum(1)
    triples = (words[:,None]>>torch.arange(0,24,8))&255
    body = torch.cat([bitmap.byte(),raw.reshape(-1,16)[~mask].flatten(),
                      books.half().view(torch.uint8).flatten(),selectors.byte(),triples.byte().flatten()])
    if narrow:
        body = body[len(bitmap):]
    blob = codec.record(layer,e,4 if narrow else 3,zlib.compress(scales.cpu().numpy().tobytes()),body.cpu().numpy().tobytes())
    return blob,expected,original*factors


def verify(store,e,blob,expected,target=67):
    magic,layer,index,mode,size,length,crc = codec.HEADER.unpack_from(blob)
    body = blob[codec.HEADER.size:]
    if (magic,layer,index,mode,length,crc)!=(b"MSP1",target,e,3,len(body),zlib.crc32(body)):
        raise ValueError("corrupt layer record")
    data = gpu.device_input(blob)
    out = np.empty(codec.N,np.float32)
    if store.decode(data,len(data),out.ctypes.data,out.size):
        raise RuntimeError("CUDA decode")
    actual = gpu.upload(out).view_as(expected)
    if not torch.equal(actual.view(torch.int32),expected.view(torch.int32)):
        raise ValueError(f"decoded weight bits differ for {e}")
    return len(data)


def run(moment=False,layer=67):
    store = gpu.Store(gpu.load("mixed_calibration"))
    fit = None
    if moment:
        from m5_cuda_moment_fit import calibrator
        fit = calibrator(store,"calwide" if layer==67 else "cal65")
    folder = gpu.LAB/(f"layer{layer}-moment-v1" if moment else "layer67-weight-v1")
    folder.mkdir(exist_ok=True)
    total = device = 0
    start = time.monotonic()
    rows = {}
    for e in range(512):
        gpu.check()
        if shutil.disk_usage(folder).free<10*2**30:
            raise SystemExit(75)
        blob,expected,original = encode(store,e,fit,layer)
        path = folder/f"{e:03d}.msp1"
        if not path.exists():
            with path.open("xb") as f:
                f.write(blob)
        saved = path.read_bytes()
        if saved!=blob:
            raise ValueError("record drift")
        device += verify(store,e,saved,expected,layer)
        total += len(saved)
        err = (expected-original).double().square().sum()
        energy = original.double().square().sum()
        rows[str(e)] = dict(sha256=hashlib.sha256(saved).hexdigest(),bytes=len(saved),
                            sse=float(err),energy=float(energy))
        if e%32==31 or not e:
            print(e+1,total,round(time.monotonic()-start,2),flush=True)
    return dict(layer=layer,experts=rows,bytes=total,resident_bytes=device,
                raw_bytes=512*(codec.N//2+codec.N//32),row2_bytes=512*codec.ROW2,
                device=torch.cuda.get_device_name(),seconds=time.monotonic()-start,
                verified_values=512*codec.N,peak_torch_bytes=torch.cuda.max_memory_allocated())


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        early = sys.argv[2:]==["65"]
        moment = early or sys.argv[2:]==["moment"]
        result = run(moment,65 if early else 67)
        if moment:
            result["calibration_sha256"] = hashlib.sha256(json.dumps(gpu.load("cuda_cal65" if early else "cuda_calwide"),sort_keys=True).encode()).hexdigest()
    mode = "pack65" if early else "momentpack" if moment else "layerpack"
    with Path(f"bench/m5_stream_cuda_{mode}.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
