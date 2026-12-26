"""Verify fixed warm-up at default grid, both boundaries and all tail widths."""
import hashlib
import json
from pathlib import Path
import sys
import time
from report_m5_cuda_sparsect import load

EXE=Path(".stream-lab")/"m5_warmedge.exe"


def run(owner):
    from check_m5_cuda_sparseprobe import capture
    binary=hashlib.sha256(EXE.read_bytes()).hexdigest()
    for panel in ("sparseedge","sparseprobe","sparselong"):
        for item in json.loads(Path(f"bench/m5_stream_{panel}_manifest.json").read_bytes()):
            n=item["length"]
            tag=(f"fetchrepeatfull_{n}_128" if panel=="sparseedge" else
                 f"sparsecli16_{n}_4" if panel=="sparseprobe" else f"sparsedecodefull_{n}_4")
            ref=load(tag)
            control=None
            for skip in (0,1):
                path=Path(f"bench/m5_stream_cuda_warmedge_{n}_{skip}.json")
                if path.exists():
                    row=json.loads(path.read_bytes())
                else:
                    row=capture(owner,item,4,True,exe=EXE,overlap=True,cli=True,
                                cap=ref.get("cap",64),skip_cal=skip)
                    row["binary"]=hashlib.sha256(EXE.read_bytes()).hexdigest()
                if (row["binary"]!=binary or row["skip_cal"]!=skip or "blocks" in row
                        or row["slots"]!=5974 or not 0<row["peak_mib"]<29000
                        or any(row[k]!=v for k,v in item.items())
                        or any(row[k]!=ref[k] for k in ("input_sha256","output_sha256","choices",
                             "digest","generated","sparse_groups","wide_forks","split_sites"))):
                    raise ValueError(f"unmatched default grid {n} {skip}")
                if skip and (row["warm_ms"]<=0 or any(row[k]!=control[k] for k in
                             ("warm_graphs","misses","output_sha256","digest"))):
                    raise ValueError("unmatched warmup")
                if not skip:
                    control=row
                if not path.exists():
                    with path.open("x") as f:
                        json.dump(row,f,indent=2,allow_nan=False)
                        f.write("\n")
                    time.sleep(6)
                print(n,skip,row["generated"],row["warm_graphs"],row["choices"],flush=True)


if __name__=="__main__":
    from check_m5_cuda_fixedwarmfull import reject
    reject(str(EXE),strict=True)
    if sys.argv[1]!="reject":
        run(sys.argv[1])
