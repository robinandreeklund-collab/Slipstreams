"""Transfer + W2 with precomputed hidden, including direct mapped reads."""
import ctypes as ct
import sys
import json
from pathlib import Path
import torch
from check_m5_cuda_w2stage import gpu,test

if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    stage = ct.CDLL(str((gpu.LAB/"w2project.dll").resolve())).project
    stage.argtypes = [ct.c_void_p]*3+[ct.c_int]*2+[ct.c_void_p]*3
    with torch.inference_mode(),torch.device("cuda"):
        rows = {layer:test(layer,stage,True) for layer in (65,67)}
    with Path("bench/m5_stream_cuda_w2project.json").open("x") as f:
        json.dump(rows,f,indent=2,allow_nan=False)
        f.write("\n")
