"""ABBA BAAB split-only 64 vs 32 blocks, unsplit fetch always 64."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_sparsefit16 import PANEL,load,report

EXE=Path(".stream-lab/m5_splitgrid.exe")


def controls(item,owner=None):
    n=item["length"]
    ref=load(f"sparsefetchfull_{n}")
    rows=[]
    for grid in (64,32):
        path=Path(f"bench/m5_stream_cuda_splitgridfull_{n}_{grid}.json")
        binary=hashlib.sha256(EXE.read_bytes()).hexdigest()
        if owner and not path.exists():
            from check_m5_cuda_sparseprobe import capture
            row=capture(owner,item,4,True,exe=EXE,overlap=True,cli=True,cap=256,blocks=64,split_grid=grid)
            row["binary"]=binary
        else:
            row=json.loads(path.read_bytes())
        if (row["binary"]!=binary or row["split_grid"]!=grid or row["slots"]!=5974
                or not 0<row["peak_mib"]<29000 or any(row[k]!=v for k,v in item.items())
                or any(row[k]!=ref[k] for k in ("blocks","digest","choices","rounds","misses","generated",
                     "output_sha256","verified_words","split_sites","wide_forks","sparse_groups","eos","cap"))):
            raise ValueError(f"unmatched split grid {n} {grid}")
        if not path.exists():
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            print(n,grid,"verified",row["choices"],flush=True)
            time.sleep(6)
        rows.append(dict(row,overlap=True))
    return rows


def schedule():
    for item in PANEL:
        refs=controls(item)
        for k,idx in enumerate((0,1,1,0,1,0,0,1)):
            yield f"splitgridtimefull_{item['length']}_{k}",item,k,4,refs[idx]


if __name__=="__main__":
    if len(sys.argv)>1:
        from check_m5_cuda_sparsect import run
        for item in PANEL:
            controls(item,sys.argv[1])
        run(sys.argv[1],exe=EXE,schedule=schedule)
    report(schedule,"split_grid",(64,32))
