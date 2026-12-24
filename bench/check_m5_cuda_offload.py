"""Measure nonresident expert transfers with and without two independent CUDA GEMVs.
The protected experts are omitted from both paths. No dynamic-cache hits or overlap.
"""
import ctypes
import hashlib
import json
from pathlib import Path
import statistics
import sys
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_layerpanel import LayerStore
from check_m5_cuda_rotate import schedules


def run():
    layer = gpu.load("cuda_momentpack")
    keep = gpu.load("cuda_layerprotect")["keep"]
    store = LayerStore({"records":layer["experts"]})
    store.folder = "layer67-moment-v1"
    trace = schedules()["recorded"]
    cold = ~torch.isin(trace,torch.tensor(keep))
    if int(cold.sum())!=1582:
        raise ValueError("calibration exposure drift")
    ids = trace[cold].unique().tolist()
    mapping = {e:i for i,e in enumerate(ids)}
    schedule = [[mapping[e] for e in row if e in mapping] for row in trace.tolist()]
    if sum(map(len,schedule))!=1582:
        raise ValueError("host schedule drift")
    stream = torch.cuda.current_stream()
    dll = ctypes.CDLL(str((gpu.LAB/"m5_stream_rotate.dll").resolve()))
    fn = dll.project_batch
    fn.argtypes = [ctypes.c_void_p]+[ctypes.c_int]*3+[ctypes.c_void_p]*4+[ctypes.c_int]
    fn.restype = ctypes.c_int
    strides = [layer[k]//512 for k in ("raw_bytes","resident_bytes")]
    host = [torch.empty(len(ids),stride,dtype=torch.uint8,device="cpu",pin_memory=True) for stride in strides]
    stage = [torch.empty(10,stride,dtype=torch.uint8) for stride in strides]
    for j,e in enumerate(ids):
        if j%16==0:
            gpu.check()
        names = [f"layers.66.experts.{e}.w{k}.weight" for k in (1,2)]
        raw = b"".join(store.raw(name+s)[0].tobytes() for s in ("_scale","") for name in names)
        packed = gpu.device_input(store.record(e))
        for i,buf in enumerate((raw,packed)):
            host[i][j].copy_(torch.frombuffer(bytearray(buf),dtype=torch.uint8))
    torch.manual_seed(127)
    inputs = [torch.randn(10,k) for k in (768,4096)]
    outputs = [torch.empty(10,k) for k in (4096,768)]
    gains = torch.zeros(10,512,dtype=torch.int8)
    def project(i,count):
        for x,y in zip(inputs,outputs,strict=True):
            rc = fn(stream.cuda_stream,count,x.shape[1],3 if i else 0,stage[i].data_ptr(),
                    x.data_ptr(),y.data_ptr(),gains.data_ptr(),1)
            if rc:
                raise RuntimeError(f"CUDA launch failed {rc}")
    errors = []
    for i in (0,1):
        for first in range(0,len(ids),10):
            gpu.check()
            group = ids[first:first+10]
            stage[i][:len(group)].copy_(host[i][first:first+len(group)],non_blocking=True)
            scales = stage[i][:len(group),:gpu.codec.N//32]
            if ((scales==0)|(scales==255)).any():
                raise ValueError("invalid exponent")
            project(i,len(group))
            store.hybrid = bool(i)
            for j,e in enumerate(group):
                weights = store.expert(gpu.replay.PRE,e)
                for x,y,w in zip(inputs,outputs,weights,strict=True):
                    ref = (w@x[j]).double()
                    errors.append((ref-y[j]).norm()/ref.norm())
    worst = float(torch.stack(errors).max())
    if not worst<1e-5:
        raise ValueError("GEMV drift")
    # Precompute the host views so Python indexing isn't part of each transfer.
    copies = [[[(stage[i][slot],host[i][e]) for slot,e in enumerate(row)]
               for row in schedule if row] for i in (0,1)]
    def replay(i,compute):
        for batch in copies[i]:
            for dst,src in batch:
                dst.copy_(src,non_blocking=True)
            if compute:
                project(i,len(batch))
    timers = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    modes = [(0,False),(1,False),(0,True),(1,True)]
    results = {str(k):[] for k in modes}
    for i,compute in modes:
        replay(i,compute)
    stream.synchronize()
    for trial in range(12):
        gpu.check()
        for j in range(4):
            k = modes[(trial+j)%4]
            timers[0].record(stream)
            replay(*k)
            timers[1].record(stream)
            timers[1].synchronize()
            results[str(k)].append(timers[0].elapsed_time(timers[1])*1000/len(schedule))
    names = ("raw_copy","mixed_copy","raw_copy_project","mixed_copy_project")
    samples = dict(zip(names,results.values(),strict=True))
    medians = {k:statistics.median(v) for k,v in samples.items()}
    print(medians,flush=True)
    return dict(device=torch.cuda.get_device_name(),positions=len(schedule),transfers=1582,
                active=len(ids),nonempty=len(copies[0]),strides=strides,max_relative_l2=worst,
                median_us=medians,samples_us=samples,
                layer_digest=hashlib.sha256(json.dumps(layer["experts"],sort_keys=True).encode()).hexdigest())


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        result = run()
    with Path("bench/m5_stream_cuda_offload.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
