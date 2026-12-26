"""Replay both transfers in sequence, joining W2 with real W1 compute.

Miss counts match compact traces. Pointers rotate across one layer and
calibration routing is independent of the misses. Not an engine timing.
"""
import ctypes
import json
from pathlib import Path
import sys
import torch
from check_m5_cuda_rowoverlap import Product, gpu, measure, replay


def joined(fn,store,product,replay=replay):
    def stage(first,stream,out,raw,k):
        def second(launch,current,dst,ref,name):
            if current!=stream or out.data_ptr()!=product.weights.data_ptr():
                raise ValueError("unmatched W1 buffer or stream")
            timings=replay(launch,current,dst,ref,name,product=product,first=first)
            product.check()
            if not torch.equal(out,raw) or not torch.equal(dst,ref):
                raise ValueError("combined replay drift")
            return timings
        return measure(fn,store,"w2",768,replay=second,scatter=True)
    data=measure(fn,store,"w1",4096,replay=stage,scatter=True,destination=product.weights)
    return dict(w2=data.pop("traces"),w1=data)


def main(series="rowjoined",trial=replay):
    gpu.owner=sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    fn=ctypes.CDLL(str((gpu.LAB/"m5_stream_rowlist.dll").resolve())).rowfetch
    fn.argtypes=[ctypes.c_void_p]*4+[ctypes.c_int]*4
    fn.restype=ctypes.c_int
    with torch.inference_mode(),torch.device("cuda"),torch.cuda.stream(torch.cuda.Stream()):
        store=gpu.Store({"records":{}})
        product=Product(store)
        result=dict(device=torch.cuda.get_device_name(),prefix=store.mixed_prefix,
                    calibration_pairs=product.pairs,**joined(fn,store,product,trial))
    with Path(f"bench/m5_stream_cuda_{series}.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=='__main__':
    main()
