"""Use the existing list mix one bucket earlier. Verify routes before timing."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_sparsefit16 import PANEL,EXE,load,report


def controls(item,owner=None):
    n=item["length"]
    ref=load(f"sparsefetchfull_{n}" if n>2100 else f"fetchrepeatfull_{n}_64")
    binary=hashlib.sha256(EXE.read_bytes()).hexdigest()
    rows=[]
    for threshold in (8192,4096):
        tag=f"amixfull_{n}_{threshold}"
        path=Path(f"bench/m5_stream_cuda_{tag}.json")
        if path.exists() or not owner:
            row=load(tag)
        else:
            from check_m5_cuda_sparsect import capture
            row=capture(owner,item,4,True,exe=EXE,overlap=True,cli=True,cap=256,blocks=64,amix=threshold)
            row["binary"]=binary
        if (row["amix"]!=threshold or row["binary"]!=binary or not 0<row["peak_mib"]<29000
                or any(row[k]!=v for k,v in item.items())
                or any(row[k]!=ref[k] for k in ("binary","slots","choices","misses","generated","digest",
                    "output_sha256","rounds","eos","verified_words","split_sites","wide_forks","blocks","sparse_groups"))):
            raise ValueError(f"{n} unmatched mix {threshold} {row['log']}")
        if not path.exists():
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            print(n,threshold,"verified",flush=True)
            time.sleep(6)
        rows.append(dict(row,overlap=True))
    return rows


def schedule():
    for item in PANEL:
        refs=controls(item)
        for k,idx in enumerate((0,1,1,0,1,0,0,1)):
            yield f"amixtimefull_{item['length']}_{k}",item,k,4,refs[idx]


if __name__=="__main__":
    if len(sys.argv)>1:
        from check_m5_cuda_sparsect import run
        for item in PANEL:
            controls(item,sys.argv[1])
        run(sys.argv[1],exe=EXE,schedule=schedule)
    report(schedule,"amix",(8192,4096))
