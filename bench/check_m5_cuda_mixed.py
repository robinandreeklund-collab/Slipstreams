"""Exercise the fixed mixed decoder on synthetic MSP1 records only."""
import ctypes
import hashlib
import json
from pathlib import Path
import sys
import zlib

import numpy as np
from check_m5_cuda_unpack import guard,codec
from m5_stream_rank import rank_index
from m5_stream_sweep_restore import payload,RESTORE


def device_input(blob):
    _,_,_,mode,size,_,_ = codec.HEADER.unpack_from(blob)
    if mode!=3:
        raise ValueError("expected mixed MSP1")
    body = memoryview(blob)[codec.HEADER.size:]
    n = codec.N//32
    flags,bases = rank_index(body[size:size+n//8],n,RESTORE)
    scales = zlib.decompress(body[:size])
    if len(scales)!=n:
        raise ValueError("scale count")
    return scales+flags.tobytes()+bases.tobytes()+bytes(body[size+n//8:])


def run(owner):
    observed = [guard(owner,True)]
    dll = ctypes.CDLL(str(Path(".stream-lab/m5_stream_unpack_mixed.dll").resolve()))
    fn = dll.decode_mixed
    fn.argtypes = [ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p,ctypes.c_int]
    fn.restype = ctypes.c_int
    n = codec.N//32
    rng = np.random.default_rng(591)
    raw = rng.integers(256,size=(n,16),dtype=np.uint8)
    ids = rng.integers(16,size=n,dtype=np.uint8)
    triples = rng.integers(256,size=(n,12),dtype=np.uint8)
    books = rng.normal(size=(16,8)).astype("<f2")
    books[0,:2] = [-0.,0.]
    scales = rng.integers(98,145,size=n,dtype=np.uint8)
    output = np.empty(codec.N,np.float32)
    for i,ix in enumerate((np.arange(RESTORE),np.arange(n-RESTORE,n),rng.choice(n,RESTORE,replace=False))):
        mask = np.ones(n,bool)
        mask[ix] = False
        body = payload(raw,books.tobytes(),ids,triples,mask)
        blob = codec.record(67,i,3,zlib.compress(scales.tobytes()),body)
        cpu = np.concatenate([w.numpy().ravel() for w in codec.decode(blob,67,i)])
        data = device_input(blob)
        if i==0:
            bad = bytearray(data)
            bad[n+n//8] ^= 1
            if (fn(bytes(bad),len(data),output.ctypes.data,output.size)!=-2 or
                    fn(data,len(data)-1,output.ctypes.data,output.size)!=-1):
                raise ValueError("malformed input accepted")
        observed.append(guard(owner))
        rc = fn(data,len(data),output.ctypes.data,output.size)
        if rc:
            raise RuntimeError(f"CUDA error {rc}")
        if not np.array_equal(cpu.view(np.uint32),output.view(np.uint32)):
            raise ValueError("decoder mismatch")
    observed.append(guard(owner))
    return dict(synthetic_layouts=["wide_prefix","wide_suffix","random"],values=3*codec.N,
                mismatches=0,invalid_inputs_rejected=2,device_buffer_bytes=len(data)+output.nbytes,
                max_sampled_device_mib=max(observed),
                kernel_sha256=hashlib.sha256(Path("tools/m5_stream_unpack_mixed.cu").read_bytes()).hexdigest())


if __name__=="__main__":
    report = run(sys.argv[1])
    print(report)
    with Path("bench/m5_stream_cuda_mixed.json").open("x") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
