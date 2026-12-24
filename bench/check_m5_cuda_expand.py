"""CUDA replay accelerator. Compare device-local expansion against the original CUDA decoders."""
import ctypes
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
import numpy as np
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_pairpanel import candidate,digest
from check_m5_cuda_rotate import schedules


class Expand:
    def __init__(self,store):
        self.store = store
        self.dll = ctypes.CDLL(str((gpu.LAB/"m5_stream_expand.dll").resolve()))
        self.fn = self.dll.expand_device
        self.fn.argtypes = [ctypes.c_void_p,ctypes.c_int]*2+[ctypes.c_int,ctypes.c_void_p]
        self.fn.restype = ctypes.c_int

    def frame(self,prefix,e,mixed):
        if mixed:
            return gpu.device_input(self.store.record(e))
        names = [f"{prefix}.experts.{e}.w{k}.weight" for k in (1,2)]
        return b"".join(memoryview(self.store.raw(name+s)[0]).cast("B")
                        for s in ("_scale","") for name in names)

    def decode(self,src,mixed):
        if not (src.is_cuda and src.is_contiguous() and src.dtype==torch.uint8
                and src.device.index==torch.cuda.current_device() and src.data_ptr()%4==0):
            raise ValueError("invalid CUDA buffer")
        out = torch.empty(gpu.codec.N,dtype=torch.float32,device=src.device)
        rc = self.fn(src.data_ptr(),src.numel(),out.data_ptr(),out.numel(),int(mixed),
                     torch.cuda.current_stream().cuda_stream)
        if rc:
            raise RuntimeError(f"CUDA expand: {rc}")
        return [v.view(shape) for v,shape in zip(out.chunk(2),gpu.codec.SHAPES,strict=True)]

    def expert(self,prefix,e):
        s = self.store
        mixed = s.hybrid and prefix==s.mixed_prefix and str(e) in s.records
        buf = self.frame(prefix,e,mixed)
        result = self.decode(gpu.upload(np.frombuffer(buf,np.uint8)),mixed)
        if mixed:
            s.used.add(e)
        return result


def enable_mixed(store):
    """Use verified device-local expansion only on the faster, compressed path."""
    check = gpu.load("cuda_expand")
    timing = gpu.load("cuda_replaytime")
    manifest = digest(store.records)
    if (store.mixed_prefix!=gpu.replay.PRE or store.folder!="layer67-moment-v1"
            or check["records"]!=manifest or timing["records"]!=manifest
            or check["device"]!=torch.cuda.get_device_name() or timing["device"]!=check["device"]
            or check["source_sha256"]!=hashlib.sha256(Path("tools/m5_stream_expand.cu").read_bytes()).hexdigest()
            or check["verified_values"]!=892*gpu.codec.N or timing["median_ratio"]>=1):
        raise ValueError("unverified accelerated replay")
    old = store.expert
    direct = Expand(store)
    def select(prefix,e):
        if store.hybrid and prefix==store.mixed_prefix and str(e) in store.records:
            return direct.expert(prefix,e)
        return old(prefix,e)
    store.expert = select


def run():
    store = candidate(67)
    ex = Expand(store)
    prefix = store.mixed_prefix
    order = sorted(map(int,store.records))
    # One bitwise pass over all 512 MXFP4 and 380 compressed experts.
    for mixed,ids in ((False,range(512)),(True,order)):
        store.hybrid = mixed
        for e in ids:
            if e%8==0:
                gpu.check()
            a = store.expert(prefix,e)
            b = ex.expert(prefix,e)
            if not all(torch.equal(x.view(torch.int32),y.view(torch.int32))
                       for x,y in zip(a,b,strict=True)):
                raise ValueError(f"expansion mismatch {mixed} {e}")
        print("verified",mixed,len(ids),flush=True)
    if store.used!=set(order):
        raise ValueError("coverage")
    actual = schedules()["recorded"]
    positions = actual[::max(1,len(actual)//16)][:16]
    trace = positions.flatten().tolist()
    samples = {}
    for mixed in (False,True):
        store.hybrid = mixed
        label = "protected" if mixed else "original"
        for path in ("baseline","direct"):
            samples[label+"_"+path] = []
        for trial in range(7):
            gpu.check()
            modes = (("baseline",store.expert),("direct",ex.expert))
            for path,fn in (modes if trial%2 else modes[::-1]):
                torch.cuda.synchronize()
                start = time.perf_counter()
                for e in trace:
                    fn(prefix,e)
                torch.cuda.synchronize()
                if trial:
                    samples[label+"_"+path].append((time.perf_counter()-start)*1e6/len(trace))
    return dict(device=torch.cuda.get_device_name(),records=digest(store.records),
                source_sha256=hashlib.sha256(Path("tools/m5_stream_expand.cu").read_bytes()).hexdigest(),
                verified_values=(512+380)*gpu.codec.N,steps=len(positions),calls=len(trace),
                compressed_calls=sum(str(e) in store.records for e in trace),
                median_us={k:statistics.median(v) for k,v in samples.items()},samples_us=samples)


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        result = run()
    print(result["median_us"],flush=True)
    with Path("bench/m5_stream_cuda_expand.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
