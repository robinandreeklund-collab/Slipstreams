"""Audit two held-aside code excerpts before starting any untraced timings."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from report_m5_cuda_sparsect import load

PANEL=json.loads(Path("bench/m5_stream_sparselong_manifest.json").read_bytes())
WIDTHS=(0,4,8)


def audit(owner):
    import check_m5_cuda_sparseprobe as base
    from check_m5_cuda_sparsewide import EXE
    binary=load("sparsewide16_2305_0")["binary"]
    for item in PANEL:
        n=item["length"]
        for w in WIDTHS:
            if hashlib.sha256(EXE.read_bytes()).hexdigest()!=binary:
                raise ValueError("unverified binary")
            path=Path(f"bench/m5_stream_cuda_sparselong16_{n}_{w}.json")
            if path.exists():
                row=json.loads(path.read_bytes())
            else:
                row=base.capture(owner,item,w,True,exe=EXE,compact=True)
                row["binary"]=binary
                with path.open("x") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                    f.write("\n")
                time.sleep(6)
            if (row["slots"]!=1885 or not 0<row["peak_mib"]<16384 or row["binary"]!=binary
                    or row["width"]!=w or any(row[k]!=v for k,v in item.items())):
                raise ValueError("audit drift")
            if w==0:
                prior,ref=path,row
            else:
                subprocess.run([sys.executable,"-B",base.__file__,owner,"compare",str(prior),str(path)],check=True)
                if any(row[k]!=ref[k] for k in ("input_sha256","output_sha256","generated","choices")):
                    raise ValueError("output drift")
                time.sleep(4)
            print(n,w,row["choices"],row["peak_mib"],flush=True)


def schedule(widths=WIDTHS,series="sparselong"):
    for item in PANEL:
        n=item["length"]
        for k,index in enumerate((0,1,2,1,2,0,2,0,1,1,0,2,0,2,1,2,1,0)):
            w=widths[index]
            yield f"{series}time16_{n}_{k}",item,k,w,load(f"{series}16_{n}_{w}")


if __name__=="__main__":
    from check_m5_cuda_sparsewide import EXE
    from check_m5_cuda_sparsect import run
    audit(sys.argv[1])
    run(sys.argv[1],exe=EXE,schedule=schedule,compact=True)
