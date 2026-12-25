"""Compare non-power-of-two sparse windows with scalar CUDA routes and cache replay."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import check_m5_cuda_sparseprobe as base
from report_m5_cuda_sparsect import load

EXE=base.LAB/"m5_sparsemid.exe"


def audit(owner):
    binary=hashlib.sha256(EXE.read_bytes()).hexdigest()
    replay=load("sparserebatch")
    if replay["capacities"][0]!=1885:
        raise ValueError("unmatched capacity")
    for item in json.loads(Path("bench/m5_stream_sparselong_manifest.json").read_bytes()):
        n=item["length"]
        prior=Path(f"bench/m5_stream_cuda_sparselong16_{n}_0.json")
        ref=json.loads(prior.read_bytes())
        case=replay["cases"][str(n)]
        if case["digest"]!=ref["digest"] or ref["slots"]!=1885:
            raise ValueError("replay trace drift")
        scalar=case["rows"]["1"]
        dense=ref["misses"]-scalar["sparse"][0]-scalar["decode"][0]
        if dense<=0:
            raise ValueError("invalid dense misses")
        for w in (4,10,12):
            if hashlib.sha256(EXE.read_bytes()).hexdigest()!=binary:
                raise ValueError("binary drift")
            path=Path(f"bench/m5_stream_cuda_sparsemid16_{n}_{w}.json")
            if not path.exists():
                row=base.capture(owner,item,w,True,exe=EXE,compact=True)
                row["binary"]=binary
                with path.open("x") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                    f.write("\n")
                time.sleep(6)
            row=json.loads(path.read_bytes())
            if (row["slots"]!=1885 or not 0<row["peak_mib"]<16384 or row["binary"]!=binary
                    or row["width"]!=w or any(row[k]!=v for k,v in item.items())):
                raise ValueError("audit drift")
            subprocess.run([sys.executable,"-B",base.__file__,owner,"compare",str(prior),str(path)],check=True)
            if any(row[k]!=ref[k] for k in ("input_sha256","output_sha256","generated","choices")):
                raise ValueError("output drift")
            pred=case["rows"][str(w)]
            expected=dense+pred["sparse"][0]+pred["decode"][0]
            if row["misses"]!=expected:
                raise ValueError((n,w,"replay mismatch",expected,row["misses"]))
            print(n,w,row["choices"],row["peak_mib"],expected,flush=True)
            time.sleep(4)


if __name__=="__main__":
    from check_m5_cuda_sparsect import run
    from report_m5_cuda_sparselong16 import schedule,report
    audit(sys.argv[1])
    run(sys.argv[1],exe=EXE,schedule=lambda: schedule((4,10,12),"sparsemid"),compact=True)
    report(mid=True)
