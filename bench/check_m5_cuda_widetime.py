"""Mirrored grouped CLI prefix timings after ordered GPU route validation."""
import hashlib
import sys
import time
import json
from pathlib import Path
from check_m5_cuda_groupcli import PANEL,EDGE,controls,load,report

from functools import partial

def arms(item,owner=None,series="widetime"):
    exe=Path(f".stream-lab/m5_{series}.exe")
    n=item["length"]
    stock=controls(item,"full")[1]
    binary=hashlib.sha256(exe.read_bytes()).hexdigest()
    rows=[]
    for wide in (False,True):
        ref=load(f"wideprefix_{n}") if wide else stock
        if series=="singletime":
            ref=load(f"singleprefix_{n}" if wide else f"widescratch_{n}")
        tag=f"{series}check_{n}_{int(wide)}"
        path=Path(f"bench/m5_stream_cuda_{tag}.json")
        if path.exists() or not owner:
            row=load(tag)
        else:
            from check_m5_cuda_sparseprobe import capture
            row=capture(owner,item,4,True,exe=exe,overlap=True,cli=True,cap=256,
                        blocks=64,amix=4096,grouped=True,wideprefix=wide)
            row["binary"]=binary
        if (row["binary"]!=binary or not 0<row["peak_mib"]<29000 or
                row["output_sha256"]!=stock["output_sha256"] or any(row[k]!=ref[k] for k in (
                "slots","choices","misses","digest","generated","input_sha256","output_sha256",
                "rounds","verified_words","split_sites","wide_forks","blocks","sparse_groups","eos","grouped","amix"))):
            raise ValueError((n,wide,row["log"]))
        if not path.exists():
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            print(n,wide,"matched",flush=True)
            time.sleep(6)
        rows.append(dict(row,overlap=True,wideprefix=wide))
    return rows

def trials(series="widetime"):
    for item in PANEL+EDGE:
        refs=arms(item,series=series)
        for k,idx in enumerate((0,1,1,0,1,0,0,1)):
            yield f"{series}_{item['length']}_{k}",item,k,4,refs[idx]

def main(series="widetime"):
    exe=Path(f".stream-lab/m5_{series}.exe")
    schedule=partial(trials,series)
    if len(sys.argv)>1:
        from check_m5_cuda_sparsect import run
        for item in PANEL+EDGE:
            arms(item,sys.argv[1],series)
        run(sys.argv[1],exe=exe,schedule=schedule)
    report(schedule,"wide_forks",(56,28) if series=="singletime" else (112,56))

if __name__=="__main__":
    main()
