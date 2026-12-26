"""Compare the existing grouped mix kernel to unmodified masked mix."""
import hashlib
from pathlib import Path
import json
import re
import sys
import time
from check_m5_cuda_sparsefit16 import PANEL,EXE,load,report

GROUP=Path(".stream-lab/m5_mixgroup.exe")
HASHES=tuple(hashlib.sha256(p.read_bytes()).hexdigest() for p in (EXE,GROUP))


def audit(row):
    if row["binary"]!=HASHES[1] or row["amix"]!=4096:
        raise ValueError("unexpected group binary or threshold")
    text=(Path(".stream-lab/mtptraces")/row["log"]).read_text(errors="replace")
    sites,=re.findall(r"m5: grouped verifier sites (\d+)",text)
    if int(sites)<8 or int(sites)%8:
        raise ValueError("grouped verifier was not captured")


def controls(item,owner=None):
    n=item["length"]
    ref=load(f"amixfull_{n}_8192")
    tag=f"mixgroup_{n}"
    path=Path(f"bench/m5_stream_cuda_{tag}.json")
    if path.exists() or not owner:
        row=load(tag)
    else:
        from check_m5_cuda_sparsect import capture
        row=capture(owner,item,4,True,exe=GROUP,overlap=True,cli=True,cap=256,blocks=64,amix=4096)
        row["binary"]=HASHES[1]
    audit(row)
    if (ref["binary"]!=HASHES[0] or ref["amix"]!=8192 or HASHES[0]==HASHES[1]
            or not 0<row["peak_mib"]<29000 or any(row[k]!=v for k,v in item.items())
            or any(row[k]!=ref[k] for k in ("slots","choices","misses","generated","digest",
                    "output_sha256","rounds","eos","verified_words","split_sites","wide_forks","blocks","sparse_groups"))):
        raise ValueError(f"{n} unmatched group {row['log']}")
    if not path.exists():
        with path.open("x") as f:
            json.dump(row,f,indent=2,allow_nan=False)
            f.write("\n")
        print(n,"grouped verified",flush=True)
        time.sleep(6)
    return [dict(v,overlap=True) for v in (ref,row)]


def schedule():
    for item in PANEL:
        refs=controls(item)
        for k,idx in enumerate((0,1,1,0,1,0,0,1)):
            tag=f"mixgrouptime_{item['length']}_{k}"
            if idx and Path(f"bench/m5_stream_cuda_{tag}.json").exists():
                audit(load(tag))
            yield tag,item,k,4,refs[idx]


if __name__=="__main__":
    if len(sys.argv)>1:
        from check_m5_cuda_sparsect import run
        for item in PANEL:
            controls(item,sys.argv[1])
        run(sys.argv[1],exe=lambda ref:GROUP if ref["binary"]==HASHES[1] else EXE,schedule=schedule)
    report(schedule,"amix",(8192,4096))
