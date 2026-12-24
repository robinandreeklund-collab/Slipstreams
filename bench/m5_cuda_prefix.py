"""Local read-only CUDA prefill snapshots. Never reuse a candidate branch or decode state."""
import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import torch

import check_m5_cuda_panel as gpu
from report_m5_cuda_panel import KEYS


def location(model,key,sha,layer):
    if key not in KEYS or layer not in (65,67) or model.s.hybrid or model.n_seen:
        raise ValueError("invalid prefix context")
    old = gpu.load("cuda_panel_"+key)
    if sha!=old["input_sha256"] or old["device"]!=torch.cuda.get_device_name():
        raise ValueError("unmatched prefix")
    files = ("params.json","consolidated.safetensors.index.json",*sorted(set(model.s.where.values())))
    stamps = []
    for name in files:
        stat = (gpu.ROOT/name).stat()
        stamps.append((name,stat.st_size,stat.st_mtime_ns))
    sources = [hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in (gpu.ref.__file__,gpu.__file__,__file__)]
    identity = [sha,layer,old["device"],torch.__version__,stamps,sources]
    folder = gpu.LAB/"prefix-v1"
    folder.mkdir(exist_ok=True)
    return folder/hashlib.sha256(json.dumps(identity).encode()).hexdigest()


def read(model,key,sha,layer,n):
    base = location(model,key,sha,layer)
    link = base.with_suffix(".sha256")
    if not link.exists():
        return False
    expected = link.read_text().strip()
    if len(expected)!=64 or any(c not in "0123456789abcdef" for c in expected):
        raise ValueError("invalid snapshot pointer")
    raw = (base.parent/(expected+".bin")).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected or len(raw)!=4*n*(model.n_streams+2)*model.dim:
        raise ValueError("invalid snapshot")
    frames = gpu.upload(np.frombuffer(raw,"<f4")).reshape(model.n_streams+2,n,model.dim)
    blk, = [b for b in model.blocks if b["f"]==layer]
    streams = frames[:-2].transpose(0,1).contiguous()
    model.inputs = blk,frames[-2],frames[-1]
    if layer==65:
        model.before = streams
    else:
        model.streams = streams
    model.state.clear()
    return True


def save(model,key,sha,streams,inputs):
    blk,y,shortcut = inputs
    base = location(model,key,sha,blk["f"])
    if base.with_suffix(".sha256").exists():
        return
    if shutil.disk_usage(base.parent).free<10*2**30:
        raise SystemExit(75)
    if not all(x.is_cuda and x.dtype==torch.float32 for x in (streams,y,shortcut)):
        raise ValueError("snapshot dtype")
    frames = torch.cat((streams.transpose(0,1),y[None],shortcut[None]))
    buf = frames.cpu().numpy().tobytes()
    digest = hashlib.sha256(buf).hexdigest()
    path = base.parent/(digest+".bin")
    if not path.exists():
        with path.open("xb") as f:
            f.write(buf)
    actual = path.read_bytes()
    if not torch.equal(gpu.upload(np.frombuffer(actual,"<i4")),frames.view(torch.int32).flatten()):
        raise ValueError("snapshot round trip")
    with base.with_suffix(".sha256").open("x") as f:
        f.write(digest)
