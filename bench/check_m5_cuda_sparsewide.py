"""Audit wider GPU mask windows against the original scalar sparse CLI."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import check_m5_cuda_sparseprobe as base

EXE=base.LAB/"m5_sparsewide.exe"
WIDTHS=(0,4,8,16,32)


def run(owner,compact=False):
    series="sparsewide16" if compact else "sparsewide"
    binary=hashlib.sha256(EXE.read_bytes()).hexdigest()
    for item in json.loads(Path("bench/m5_stream_sparseprobe_manifest.json").read_bytes()):
        n=item["length"]
        prior=Path(f"bench/m5_stream_cuda_sparseprobe_{n}_0.json")
        ref=json.loads(prior.read_bytes())
        for w in WIDTHS:
            if hashlib.sha256(EXE.read_bytes()).hexdigest()!=binary:
                raise ValueError("binary drift")
            path=Path(f"bench/m5_stream_cuda_{series}_{n}_{w}.json")
            if path.exists():
                row=json.loads(path.read_bytes())
            else:
                row=base.capture(owner,item,w,True,exe=EXE,compact=compact)
                row["binary"]=binary
                with path.open("x") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                    f.write("\n")
                time.sleep(6)
            if compact and (row["slots"]!=1885 or not 0<row["peak_mib"]<16384):
                raise ValueError("compact budget")
            if row["binary"]!=binary or row["width"]!=w or any(row[k]!=v for k,v in item.items()):
                raise ValueError("audit drift")
            print(n,w,row["choices"],row["peak_mib"],flush=True)
            subprocess.run([sys.executable,"-B",base.__file__,owner,"compare",str(prior),str(path)],check=True)
            if any(row[k]!=ref[k] for k in ("input_sha256","output_sha256","generated","choices")):
                raise ValueError("output drift")
            if w in (0,4):
                old=json.loads(Path(f"bench/m5_stream_cuda_sparseprobe_{n}_{w}.json").read_bytes())
                if row["digest"]!=old["digest"] or (not compact and row["misses"]!=old["misses"]):
                    raise ValueError("control drift")
            time.sleep(4)


if __name__=="__main__":
    run(sys.argv[1])
