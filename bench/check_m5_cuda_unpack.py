"""Bitwise CPU/CUDA comparison for the frozen sublayer 67 reserve sample."""
import ctypes
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zlib

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import m5_ref as ref
import m5_stream_pilot as codec


def guard(owner,initial=False):
    shared = Path("../slipstream-handoff/engine/tools/gpu.lock/owner")
    if shared.read_text().strip()!=owner or Path(".stream-lab/pause.flag").exists():
        raise SystemExit(75)
    if any(Path("..").glob("slip*/bench/results/codex-chat/interactive.flag")):
        raise SystemExit(75)
    line = subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=memory.used,utilization.gpu",
                                    "--format=csv,noheader,nounits"],text=True)
    used,busy = map(int,line.split(","))
    if not 0 < used < (2700 if initial else 4096) or busy > 25:
        raise SystemExit(75)
    return used


def run(owner, observe=None, encoder=None):
    observed = [guard(owner,True)]
    plan = json.loads(Path("bench/m5_stream_reserve_plan.json").read_bytes())
    store = ref.Store(Path.home()/".cache/inferensmotor/mistral5-nano-release")
    dll = ctypes.CDLL(str(Path(".stream-lab/m5_stream_unpack.dll").resolve()))
    fn = dll.decode_msp1
    fn.argtypes = [ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p,ctypes.c_int]
    fn.restype = ctypes.c_int
    out = np.empty(codec.N,np.float32)
    count = codec.N//32
    checked = []
    for e in plan["selected"]:
        if e in plan["policies"]["sensitivity"]["keep"]:
            continue
        def parts(suffix):
            return [store.raw(f"layers.66.experts.{e}.w{i}.weight"+suffix)[0] for i in (1,2)]
        packed = np.concatenate([r.reshape(-1,16) for r in parts("")])
        scales = np.concatenate([r.ravel() for r in parts("_scale")])
        if encoder is None:
            blob = next(b for name,b in codec.encode(packed,scales,67,e) if name=="adaptive-all")
            expected_record = plan["records"][str(e)]
        else:
            blob,expected_record = encoder(e,packed,scales)
            if len(blob)!=plan["records"][str(e)]["bytes"]:
                raise ValueError("unequal payload")
        if hashlib.sha256(blob).hexdigest()!=expected_record["sha256"]:
            raise ValueError("payload drift")
        cpu = codec.decode(blob,67,e)
        expected = np.concatenate([v.numpy().ravel() for v in cpu])
        _,_,_,mode,size,_,_ = codec.HEADER.unpack_from(blob)
        body = blob[codec.HEADER.size:]
        if mode!=3 or body[size:size+count//8]!=bytes([255])*(count//8):
            raise ValueError("only all-narrow records supported")
        data = zlib.decompress(body[:size])+body[size+count//8:]
        if len(data)!=count+256+count//2+codec.N*3//8:
            raise ValueError("geometry")
        observed.append(guard(owner))
        rc = fn(data,len(data),out.ctypes.data,out.size)
        if rc:
            raise RuntimeError(f"CUDA error {rc}")
        errors = np.count_nonzero(expected.view(np.uint32)!=out.view(np.uint32))
        if errors:
            raise ValueError(f"{e}: {errors} bitwise mismatches")
        if observe is not None:
            observe(e,store,cpu,out)
        checked.append(e)
        print(e,"exact",flush=True)
    observed.append(guard(owner))
    if len(set(checked))!=24:
        raise ValueError("coverage")
    return dict(experts=checked,values=len(checked)*codec.N,mismatches=0,
                max_sampled_device_mib=max(observed),device_buffer_bytes=len(data)+out.nbytes,
                kernel_sha256=hashlib.sha256(Path("tools/m5_stream_unpack.cu").read_bytes()).hexdigest())


if __name__=="__main__":
    report = run(sys.argv[1])
    print(report)
    with Path("bench/m5_stream_cuda_unpack.json").open("x") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
