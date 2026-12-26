"""W2 scatter concurrent with the engine's W1 kernel on real calibration inputs."""
import ctypes
import functools
import json
from pathlib import Path
import sys
import torch
from check_m5_cuda_gain import inputs
from check_m5_cuda_rowfetch import gpu,load_plane,measure
from check_m5_cuda_rowearlytrace import replay


class Product:
    def __init__(self,store):
        self.fn=ctypes.CDLL(str((gpu.LAB/"m5_stream_rowproduct.dll").resolve())).rowproduct
        self.fn.argtypes=[ctypes.c_void_p]*4
        self.fn.restype=ctypes.c_int
        plan=gpu.load("reserve_plan")
        _,z,ids,_=inputs(store,"calibration",plan["calibration_ids_sha256"])
        self.weights=load_plane(store,"w1",4096).to("cuda")
        self.pairs=min(128,len(z)//2)
        n=self.pairs*2
        self.z=z[:n].float().contiguous()
        if self.z.shape!=(n,768) or n<2 or not torch.isfinite(self.z).all():
            raise ValueError("invalid calibration inputs")
        self.ep=torch.zeros((n,15),dtype=torch.int64)
        self.ep[:,:10]=ids[:n].long()*self.weights.stride(0)+self.weights.data_ptr()
        self.h=torch.empty((self.pairs,2,10,4096),dtype=torch.float32)
        self.side=torch.cuda.Stream()
        for i in range(self.pairs):
            self.launch(i,torch.cuda.current_stream())
        self.expected=self.h.clone()
        if not torch.isfinite(self.expected).all() or not self.expected.any():
            raise ValueError("invalid W1 reference")
        self.h.zero_()

    def launch(self,i,stream):
        i%=self.pairs
        rc=self.fn(stream.cuda_stream,self.ep[2*i].data_ptr(),self.z[2*i].data_ptr(),self.h[i].data_ptr())
        if rc:
            raise ValueError(rc)

    def check(self):
        if not torch.equal(self.expected.view(torch.int32),self.h.view(torch.int32)):
            raise ValueError("concurrent W1 drift")
        self.h.zero_()


if __name__=="__main__":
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
        w2=measure(fn,store,"w2",768,replay=functools.partial(replay,product=product),scatter=True)
        result=dict(device=torch.cuda.get_device_name(),prefix=store.mixed_prefix,
                    calibration_pairs=product.pairs,w2=w2)
    with Path("bench/m5_stream_cuda_rowoverlap.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
