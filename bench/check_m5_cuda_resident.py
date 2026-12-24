"""CUDA-resident projection microbenchmark. Excludes staging, routing and synchronization."""
import ctypes
import hashlib
import json
from pathlib import Path
import statistics
import sys
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_gainpanel import GainStore
from report_m5_cuda_gain import audit,read

FORMATS = ("mxfp4","mixed","grouped","fast","fast_grouped")


def run():
    manifest = gpu.load("mixed_calibration")
    gain = gpu.load("cuda_groupgain")
    audit(gain,manifest)
    if not gain["passed"]:
        raise ValueError("unapproved calibration")
    store = GainStore(manifest,gain)
    gains = torch.frombuffer(bytearray(read(gain)),dtype=torch.int8).cuda().reshape(24,512)
    dll = ctypes.CDLL(str((gpu.LAB/"m5_stream_resident.dll").resolve()))
    fn = dll.project_batch
    fn.argtypes = [ctypes.c_void_p]+[ctypes.c_int]*3+[ctypes.c_void_p]*4+[ctypes.c_int]
    fn.restype = ctypes.c_int
    stream = torch.cuda.current_stream()
    torch.manual_seed(127)
    inputs = {cols:torch.randn(24,cols) for cols in (768,4096)}
    expected = {(cols,i):[] for cols in inputs for i in range(3)}
    raw,packed = [],[]
    for idx,e in enumerate(gain["order"]):
        gpu.check()
        names = [f"layers.66.experts.{e}.w{k}.weight" for k in (1,2)]
        buf = b"".join(store.raw(name+suffix)[0].tobytes() for suffix in ("_scale","") for name in names)
        if len(buf)!=gpu.codec.N//2+gpu.codec.N//32:
            raise ValueError("raw size")
        raw.append(torch.frombuffer(bytearray(buf),dtype=torch.uint8).cuda())
        blob = gpu.device_input(gpu.read(manifest["records"][str(e)]["mixed"]))
        packed.append(torch.frombuffer(bytearray(blob),dtype=torch.uint8).cuda())
        store.hybrid = False
        original = store.expert(gpu.replay.PRE,e)
        store.hybrid = True
        mixed = gpu.Store.expert(store,gpu.replay.PRE,e)
        grouped = store.expert(gpu.replay.PRE,e)
        for i,weights in enumerate((original,mixed,grouped)):
            for w in weights:
                cols = w.shape[1]
                expected[cols,i].append(w@inputs[cols][idx])
    buffers = [torch.stack(raw),torch.stack(packed)]
    for buf in buffers:
        scales = buf[:,:gpu.codec.N//32]
        if ((scales==0)|(scales==255)).any():
            raise ValueError("fast path exponent out of range")
    errors,results = {},{}
    for cols,x in inputs.items():
        out = torch.empty(24,gpu.codec.N//2//cols)
        def project(count,i,reps):
            rc = fn(stream.cuda_stream,count,cols,i,buffers[int(i>0)].data_ptr(),
                    x.data_ptr(),out.data_ptr(),gains.data_ptr(),reps)
            if rc:
                raise RuntimeError(f"CUDA launch failed {rc}")
        for i,name in enumerate(FORMATS):
            project(24,i,1)
            ref = torch.stack(expected[cols,i if i<3 else i-2]).double()
            err = ((out.double()-ref).norm(dim=1)/ref.norm(dim=1)).max().item()
            if not err<1e-5:
                raise ValueError((cols,name,err))
            errors[f"{cols}_{name}"] = err
        for count in (1,10,24):
            gpu.check()
            modes = (0,1,3) if cols==768 else (0,1,2,3,4)
            for i in modes:
                project(count,i,24)
            stream.synchronize()
            times = {FORMATS[i]:[] for i in modes}
            start,end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            for trial in range(15):
                for j in range(len(modes)):
                    i = modes[(j+trial)%len(modes)]
                    start.record(stream)
                    project(count,i,64)
                    end.record(stream)
                    end.synchronize()
                    times[FORMATS[i]].append(start.elapsed_time(end)*1000/64)
            medians = {k:statistics.median(v) for k,v in times.items()}
            results[f"{cols}_{count}"] = dict(median_us=medians,samples_us=times)
            print(cols,count,medians,flush=True)
    sources = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
               (Path("tools/m5_stream_mixed.cuh"),Path("tools/m5_stream_resident.cu"))}
    return dict(device=torch.cuda.get_device_name(),sources=sources,gain_sha256=gain["gain_sha256"],
                bytes_per_expert=[b.shape[1] for b in buffers],errors=errors,results=results)


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        result = run()
    with Path("bench/m5_stream_cuda_fastresident.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
