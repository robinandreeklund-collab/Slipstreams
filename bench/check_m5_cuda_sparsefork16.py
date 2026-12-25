"""Audit the dense/sparse boundary using stock verifier scratch and GPU routing."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import check_m5_cuda_sparseprobe as base

EXE=base.LAB/"m5_sparsefork.exe"


def audit(owner):
    binary=hashlib.sha256(EXE.read_bytes()).hexdigest()
    for item in json.loads(Path("bench/m5_stream_sparseprobe_manifest.json").read_bytes()):
        n=item["length"]
        prior=Path(f"bench/m5_stream_cuda_sparsewide16_{n}_0.json")
        ref=json.loads(prior.read_bytes())
        for w,overlap in ((0,False),(4,False),(0,True),(4,True)):
            if hashlib.sha256(EXE.read_bytes()).hexdigest()!=binary:
                raise ValueError("binary drift")
            path=Path(f"bench/m5_stream_cuda_sparsefork16_{n}_{w}_{int(overlap)}.json")
            if not path.exists():
                row=base.capture(owner,item,w,True,exe=EXE,compact=True,overlap=overlap)
                row.update(binary=binary,overlap=overlap)
                with path.open("x") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                    f.write("\n")
                time.sleep(6)
            row=json.loads(path.read_bytes())
            if (row["slots"]!=1885 or not 0<row["peak_mib"]<16384 or row["binary"]!=binary
                    or row["width"]!=w or any(row[k]!=v for k,v in item.items())
                    or row["overlap"]!=overlap or row.get("wide_forks",0)!=112*int(overlap)
                    or (row.get("split_sites",0)>=28)!=overlap):
                raise ValueError("audit drift")
            subprocess.run([sys.executable,"-B",base.__file__,owner,"compare",str(prior),str(path)],check=True)
            if any(row[k]!=ref[k] for k in ("input_sha256","output_sha256","generated","choices")):
                raise ValueError("output drift")
            print(n,w,overlap,row["choices"],row["peak_mib"],flush=True)
            time.sleep(4)


if __name__=="__main__":
    from check_m5_cuda_sparsect import run
    from report_m5_cuda_sparsefork16 import schedule,report
    audit(sys.argv[1])
    run(sys.argv[1],exe=EXE,schedule=schedule,compact=True)
    report()
