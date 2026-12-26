"""Uninstrumented M5 binary, default versus grouped at bucket 4096."""
from functools import partial
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from check_m5_cuda_sparsefit16 import PANEL,load,report
from check_m5_cuda_fetchrepeat16 import PANEL as EDGE

EXE=Path(".stream-lab/m5_groupcli.exe")


def conflicts():
    for flag in ("--no-attn-list","--win-rows","--win-check"):
        for args in ([flag,"--mix-group"],["--mix-group",flag]):
            r=subprocess.run([str(EXE),"no-model",*args],capture_output=True,timeout=10)
            if not r.returncode or b"--mix-group requires batched list attention" not in r.stderr:
                raise ValueError((args,r.returncode,r.stderr[:160]))
    print("six CLI conflicts rejected",flush=True)


def controls(item,budget,owner=None):
    n=item["length"]
    ref=load(f"sparsefetch{budget}_{n}" if n>2100 else f"fetchrepeat{budget}_{n}_64")
    binary=hashlib.sha256(EXE.read_bytes()).hexdigest()
    compact=budget=="16"
    rows=[]
    for group in (False,True):
        tag=f"groupcli{budget}_{n}_{int(group)}"
        path=Path(f"bench/m5_stream_cuda_{tag}.json")
        if path.exists() or not owner:
            row=load(tag)
        else:
            from check_m5_cuda_sparsect import capture
            row=capture(owner,item,4,True,exe=EXE,overlap=True,cli=True,cap=256,blocks=64,
                        amix=4096 if group else 8192,grouped=group,compact=compact,balanced=compact)
            row["binary"]=binary
        if (row["amix"]!=(4096 if group else 8192) or row.get("grouped",False)!=group
                or row["binary"]!=binary or not 0<row["peak_mib"]<(16384 if compact else 29000)
                or row["slots"]!=(2262 if compact else 5974) or any(row[k]!=v for k,v in item.items())
                or any(row[k]!=ref[k] for k in ("slots","choices","misses","generated","digest",
                    "output_sha256","rounds","eos","verified_words","split_sites","wide_forks","blocks","sparse_groups"))):
            raise ValueError(f"{n} unmatched group {group} {row['log']}")
        if not path.exists():
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            print(tag,"verified",flush=True)
            time.sleep(6)
        rows.append(dict(row,overlap=True))
    return rows


def schedule(budget):
    for item in PANEL+EDGE:
        refs=controls(item,budget)
        for k,idx in enumerate((1,0,0,1,0,1,1,0)):
            yield f"groupclitime{budget}_{item['length']}_{k}",item,k,4,refs[idx]


def main(budget="full"):
    trials=partial(schedule,budget)
    if len(sys.argv)>1:
        from check_m5_cuda_sparsect import run
        conflicts()
        for item in PANEL+EDGE:
            controls(item,budget,sys.argv[1])
        run(sys.argv[1],exe=EXE,schedule=trials,compact=budget=="16")
    report(trials,"amix",(8192,4096))


if __name__=="__main__":
    main()
