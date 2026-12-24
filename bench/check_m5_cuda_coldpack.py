"""MSP1 pilot mode 4: omit the constant all-narrow bitmap for unseen experts."""
import ctypes
import hashlib
import json
from pathlib import Path
import shutil
import sys
import zlib
import numpy as np
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_layerpack import encode
from check_m5_cuda_pairpanel import candidate,digest
from m5_cuda_moment_fit import calibrator


class Narrow:
    def __init__(self):
        self.dll = ctypes.CDLL(str((gpu.LAB/"m5_stream_unpack.dll").resolve()))
        self.fn = self.dll.decode_msp1
        self.fn.argtypes = [ctypes.c_void_p,ctypes.c_int]*2
        self.fn.restype = ctypes.c_int

    def decode(self,blob,e):
        c = gpu.codec
        magic,layer,index,mode,size,length,crc = c.HEADER.unpack_from(blob)
        body = blob[c.HEADER.size:]
        if (magic,layer,index,mode,length,crc)!=(b"MSP1",67,e,4,len(body),zlib.crc32(body)):
            raise ValueError("compact header mismatch")
        scales = zlib.decompress(body[:size])
        if len(scales)!=c.N//32 or len(body)-size!=256+c.N//64+c.N*3//8:
            raise ValueError("compact geometry")
        frame = scales+body[size:]
        out = np.empty(c.N,np.float32)
        if self.fn(frame,len(frame),out.ctypes.data,out.size):
            raise RuntimeError("compact CUDA decode")
        return gpu.upload(out)


def run():
    layer = gpu.load("cuda_momentpack")
    plan = gpu.load("cuda_momentprotect")
    if not plan["passed"] or layer["calibration_sha256"]!=plan["calibration_sha256"]:
        raise ValueError("calibration identity")
    store = candidate(67)
    from check_m5_cuda_gain import wide_data
    _,routes,_ = wide_data(gpu.load("reserve_plan"),include_headers=True)
    inactive = torch.where(torch.bincount(routes.flatten(),minlength=512)==0)[0].tolist()
    if len(inactive)!=173 or set(inactive)&set(plan["keep"]):
        raise ValueError("unseen expert count")
    fit = calibrator(store)
    decoder = Narrow()
    folder = gpu.LAB/"layer67-cold-v1"
    folder.mkdir(exist_ok=True)
    records = dict(layer["experts"])
    for j,e in enumerate(inactive):
        gpu.check()
        if shutil.disk_usage(folder).free<10*2**30:
            raise SystemExit(75)
        blob,expected,_ = encode(store,e,fit,narrow=True)
        path = folder/f"{e:03d}.msp1"
        if not path.exists():
            with path.open("xb") as f:
                f.write(blob)
        saved = path.read_bytes()
        if saved!=blob or len(saved)!=records[str(e)]["bytes"]-65792:
            raise ValueError("compact record size")
        actual = decoder.decode(saved,e)
        if not torch.equal(actual.view(torch.int32),expected.flatten().view(torch.int32)):
            raise ValueError("CUDA reconstruction drift")
        records[str(e)] = dict(bytes=len(saved),sha256=hashlib.sha256(saved).hexdigest())
        if j%40==0:
            print(j,flush=True)
    # Two bits per expert distinguish original, mixed, and all-narrow.
    size = 128+sum(r["bytes"] for r in records.values())
    keep = []
    for e in sorted(range(512),key=lambda i:-plan["scores"][i]):
        delta = gpu.codec.ROW2-records[str(e)]["bytes"]
        if size+delta>.85*layer["row2_bytes"]:
            break
        if e in inactive:
            raise ValueError("invalid ranking")
        size += delta
        keep.append(e)
        del records[str(e)]
    if not set(plan["keep"])<set(keep) or size>.85*layer["row2_bytes"]:
        raise ValueError("no budget benefit")
    return dict(records=records,keep=keep,narrow=inactive,bytes=size,metadata=128,
                manifest_sha256=digest(records),calibration_sha256=plan["calibration_sha256"],
                verified_values=len(inactive)*gpu.codec.N,device=torch.cuda.get_device_name())


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        result = run()
    print(len(result["keep"]),result["bytes"],flush=True)
    with Path("bench/m5_stream_cuda_coldpack.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
