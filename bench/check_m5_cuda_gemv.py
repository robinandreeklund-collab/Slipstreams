"""Check register-only mixed matrix-vector products, no inference timing."""
import ctypes
import hashlib
import json
from pathlib import Path
import sys
import zlib

import numpy as np
from check_m5_cuda_mixed import guard,codec,device_input,payload,RESTORE


def run(owner):
    observed = [guard(owner,True)]
    dll = ctypes.CDLL(str(Path(".stream-lab/m5_stream_gemv.dll").resolve()))
    fn = dll.project_mixed
    fn.argtypes = [ctypes.c_void_p,ctypes.c_int]*3
    fn.restype = ctypes.c_int
    unpack = dll.decode_mixed
    unpack.argtypes = [ctypes.c_void_p,ctypes.c_int]*2
    unpack.restype = ctypes.c_int
    n = codec.N//32
    rng = np.random.default_rng(152)
    raw = rng.integers(256,size=(n,16),dtype=np.uint8)
    ids = rng.integers(16,size=n,dtype=np.uint8)
    triples = rng.integers(256,size=(n,12),dtype=np.uint8)
    books = (rng.integers(-32,33,size=(16,8))/8).astype("<f2")
    scales = rng.integers(126,129,size=n,dtype=np.uint8)
    rows = []
    for i,ix in enumerate((np.arange(RESTORE),np.arange(n-RESTORE,n),rng.choice(n,RESTORE,replace=False))):
        mask = np.ones(n,bool)
        mask[ix] = False
        body = payload(raw,books.tobytes(),ids,triples,mask)
        blob = codec.record(67,i,3,zlib.compress(scales.tobytes()),body)
        matrices = codec.decode(blob,67,i)
        data = device_input(blob)
        out = np.empty(codec.N,np.float32)
        observed.append(guard(owner))
        rc = unpack(data,len(data),out.ctypes.data,out.size)
        if rc or not np.array_equal(out.view(np.uint32),np.concatenate(
                [a.numpy().ravel() for a in matrices]).view(np.uint32)):
            raise ValueError("unpack drift")
        for a in matrices:
            m,k = a.shape
            y = np.empty(m,np.float32)
            x = rng.integers(-3,4,size=k).astype(np.float32)
            observed.append(guard(owner))
            if fn(data,len(data),x.ctypes.data,k,y.ctypes.data,m-1)!=-1:
                raise ValueError("invalid shape accepted")
            rc = fn(data,len(data),x.ctypes.data,k,y.ctypes.data,m)
            if rc or not np.array_equal(y,a.numpy()@x):
                raise ValueError("exact projection failed")
            x = rng.normal(size=k).astype(np.float32)
            rc = fn(data,len(data),x.ctypes.data,k,y.ctypes.data,m)
            ref = a.numpy().astype(np.float64)@x
            relative = float(np.linalg.norm(y-ref)/np.linalg.norm(ref))
            if rc or not relative<1e-6:
                raise ValueError("float projection failed")
            rows.append(dict(layout=i,rows=m,cols=k,relative_l2=relative))
    observed.append(guard(owner))
    files = ("m5_stream_mixed.cuh","m5_stream_unpack_mixed.cu","m5_stream_gemv.cu")
    return dict(synthetic=True,exact_outputs=sum(r["rows"] for r in rows),float_checks=rows,
                projection_buffer_bytes=len(data)+4*(768+4096),max_sampled_device_mib=max(observed),
                sources={f:hashlib.sha256((Path("tools")/f).read_bytes()).hexdigest() for f in files})


if __name__=="__main__":
    report = run(sys.argv[1])
    print(report)
    with Path("bench/m5_stream_cuda_gemv.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
