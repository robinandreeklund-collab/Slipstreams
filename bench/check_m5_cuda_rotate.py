"""Matched hot, rotating, and recorded routing schedules. No PCIe traffic inside timers."""
import ctypes
import hashlib
import json
from pathlib import Path
import statistics
import sys
import numpy as np
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_layerpanel import LayerStore


def schedules():
    actual = []
    for row in gpu.load("cuda_calwide")["cases"].values():
        digest = row["cache"]["routes"]
        raw = (gpu.LAB/"calwide"/(digest+".bin")).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=digest:
            raise ValueError("route cache drift")
        actual.append(gpu.upload(np.frombuffer(raw,"<i8").reshape(row["positions"],10)))
    actual = torch.cat(actual)
    if not ((actual>=0)&(actual<512)).all() or not (actual.sort(1).values.diff(dim=1)>0).all():
        raise ValueError("invalid routes")
    hot = actual[:1].expand(len(actual),10)
    rotating = torch.arange(actual.numel()).reshape_as(actual)%512
    return {k:x.int().contiguous() for k,x in (("hot",hot),("rotating",rotating),("recorded",actual))}


def run():
    layer = gpu.load("cuda_layerpack")
    store = LayerStore({"records":layer["experts"]})
    stream = torch.cuda.current_stream()
    dll = ctypes.CDLL(str((gpu.LAB/"m5_stream_rotate.dll").resolve()))
    fn = dll.project_routes
    ptr = ctypes.c_void_p
    fn.argtypes = [ptr,ctypes.c_int,ptr,ptr,ctypes.c_int,ptr,ptr,ptr,ptr]
    fn.restype = ctypes.c_int
    torch.manual_seed(127)
    inputs = [torch.randn(10,c) for c in (768,4096)]
    outputs = [torch.empty(10,c) for c in (4096,768)]
    paths = schedules()
    buffers = [torch.empty(512,layer[key]//512,dtype=torch.uint8) for key in ("raw_bytes","resident_bytes")]
    for e in range(512):
        if e%16==0:
            gpu.check()
        names = [f"layers.66.experts.{e}.w{k}.weight" for k in (1,2)]
        raw = b"".join(store.raw(name+s)[0].tobytes() for s in ("_scale","") for name in names)
        packed = gpu.device_input(store.record(e))
        for buf,src in zip(buffers,(raw,packed),strict=True):
            buf[e].copy_(torch.frombuffer(bytearray(src),dtype=torch.uint8))
    for buf in buffers:
        scales = buf[:,:gpu.codec.N//32]
        if ((scales==0)|(scales==255)).any():
            raise ValueError("fast path exponent out of range")
    modes = {0:"mxfp4",1:"mixed",3:"fast"}
    def project(i,routes):
        rc = fn(stream.cuda_stream,i,buffers[int(i>0)].data_ptr(),routes.data_ptr(),len(routes),
                *(x.data_ptr() for x in inputs+outputs))
        if rc:
            raise RuntimeError(f"CUDA error {rc}")
    errors = {}
    # Validate selected non-contiguous IDs including first and last records.
    for row in (paths["rotating"][51:52],paths["recorded"][:1]):
        refs = {}
        for hybrid in (False,True):
            store.hybrid = hybrid
            weights = [store.expert(gpu.replay.PRE,e) for e in row[0].tolist()]
            refs[hybrid] = [torch.stack([w[j]@x[k] for k,w in enumerate(weights)]) for j,x in enumerate(inputs)]
            del weights
        for i,name in modes.items():
            project(i,row)
            for x,y in zip(outputs,refs[i>0],strict=True):
                err = float(((x.double()-y).norm(dim=1)/y.double().norm(dim=1)).max())
                if not err<1e-5:
                    raise ValueError((name,err))
                errors[name] = max(errors.get(name,0.),err)
        del refs
    stream.synchronize()
    start,end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    results = {}
    for key,routes in paths.items():
        times = {name:[] for name in modes.values()}
        for i in modes:
            project(i,routes)
        stream.synchronize()
        for trial in range(12):
            gpu.check()
            for j in range(3):
                i = list(modes)[(trial+j)%3]
                start.record(stream)
                project(i,routes)
                end.record(stream)
                end.synchronize()
                times[modes[i]].append(start.elapsed_time(end)*1000/len(routes))
        medians = {k:statistics.median(v) for k,v in times.items()}
        results[key] = dict(median_us=medians,samples_us=times,steps=len(routes),
                            experts=int(routes.unique().numel()))
        print(key,medians,flush=True)
    sources = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
               map(Path,("tools/m5_stream_mixed.cuh","tools/m5_stream_resident.cu","tools/m5_stream_rotate.cu"))}
    return dict(device=torch.cuda.get_device_name(),sources=sources,errors=errors,results=results,
                peak_allocated=torch.cuda.max_memory_allocated())


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.20)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        result = run()
    with Path("bench/m5_stream_cuda_rotate.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
