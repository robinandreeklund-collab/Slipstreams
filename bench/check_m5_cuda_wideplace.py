"""Exercise the wide eviction key at high clocks and non-power-of-two capacities."""
import ctypes
import json
from pathlib import Path
import sys
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_answercache import read, simulate, pack, traces


def run():
    dll = ctypes.CDLL(str((gpu.LAB/"m5_stream_wideplace.dll").resolve()))
    fn = dll.launch_place
    fn.argtypes = [ctypes.c_void_p,ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*16+[ctypes.c_int]
    fn.restype = ctypes.c_int
    train = torch.cat(traces("calwide"))
    prior = torch.bincount(train.flatten().long(),minlength=28*512).argsort(descending=True,stable=True)
    stream = torch.cuda.current_stream()
    results = {}
    for key in ("breadth_en","dispatch_sv"):
        r = gpu.load("cuda_evaltrace_"+key)
        prompt = read(r["prefill"],r["prompt_length"])
        n = r["positions"]
        decode = read(r["routes"],n)
        freq = torch.bincount(prompt.flatten().long(),minlength=28*512)
        order = prior[freq[prior].argsort(descending=True,stable=True)]
        part = pack(torch.cat([prompt,decode]),n,128)
        blocks = [x.transpose(0,1).remainder(512).contiguous() for x in prompt.split(128)]
        ids = decode.remainder(512).contiguous()
        for cap in (512,2016,4032,5964,8192):
            gpu.check()
            bonus = torch.zeros((2,28*512),dtype=torch.int32)
            bonus[1,order[:cap*5//6]] = 224
            expected = simulate([part],[(cap,0,bonus[0,:0])]*2,bonus,
                                activate=len(part[1])-28*n).flatten(1)
            credits = bonus[1].byte()
            storage = torch.empty(cap*16,dtype=torch.uint8)
            pool = torch.tensor([storage.data_ptr()])
            host = pool.expand(28).contiguous()
            w = torch.ones(1280)
            ep = torch.empty((128,15),dtype=torch.int64)
            src,dst = [torch.empty(512,dtype=torch.int64) for _ in range(2)]
            for policy in (0,1):
                snapshots = None
                for origin in (0,1048575,2**32-1-expected.shape[1]):
                    place,owner,used,clock,stat = [torch.zeros(sz,dtype=torch.int32)
                                                  for sz in (14336,cap,cap,1,4)]
                    place.fill_(-1)
                    owner.fill_(-1)
                    clock.fill_(origin if origin<2**31 else origin-2**32)
                    ref = torch.zeros(cap,dtype=torch.uint8)
                    use = torch.zeros(14336,dtype=torch.int64)
                    misses = torch.full((expected.shape[1],),-1,dtype=torch.int32)
                    def launch(p,count,x,out):
                        args = (place,owner,used,clock,ref,pool,host,use,stat,credits,x,w,ep,src,dst,out)
                        if fn(stream.cuda_stream,p,count,*[v.data_ptr() for v in args],cap):
                            raise ValueError("launch failed")
                    for j,x in enumerate(blocks):
                        launch(0,x.shape[1],x,misses[28*j:])
                    if policy:
                        ref.copy_(torch.where(owner>=0,credits[owner.long()],0))
                    launch(policy,-n,ids,misses[-28*n:])
                    if (int(stat[0]) or not torch.equal(misses,expected[policy])
                            or int(clock[0])%2**32!=origin+len(misses)):
                        raise ValueError((key,cap,policy,origin,"per-visit parity"))
                    if snapshots is None:
                        snapshots = (place,owner)
                    elif not torch.equal(place,snapshots[0]) or not torch.equal(owner,snapshots[1]):
                        raise ValueError("clock dependent placement")
            results[f"{key}_{cap}"] = expected[:,-28*n:].sum(1).tolist()
            print(key,cap,results[f"{key}_{cap}"],flush=True)
    return dict(device=torch.cuda.get_device_name(),clocks=["zero","20bit_boundary","end_at_uint32_max"],
                decode_misses=results)


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.device("cuda"):
        result = run()
    with Path("bench/m5_stream_cuda_wideplace.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
