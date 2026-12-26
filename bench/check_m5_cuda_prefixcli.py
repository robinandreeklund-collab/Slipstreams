"""Audit the candidate public prefix option against all three independently traced paths."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time
from check_m5_cuda_groupcli import PANEL,EDGE,controls,load

EXE=Path(".stream-lab/m5_prefixcli.exe")

def conflicts():
    for args in ([],["0"],["512"],["1024x"],["2049"],["1024","--prefix-rows","2048"],
                 ["1024"],["2048","--mix-group","--amix-from","4096"],
                 ["1024","--sparse-prefill","--mix-group","--amix-from","4096","--bench"]):
        r=subprocess.run([str(EXE),"no-model","--prefix-rows",*args],capture_output=True,timeout=10)
        if not r.returncode or b"--prefix-rows requires" not in r.stderr:
            raise ValueError((args,r.returncode,r.stderr[:160]))
    print("nine invalid CLI requests rejected",flush=True)

def audit(owner=None):
    binary=hashlib.sha256(EXE.read_bytes()).hexdigest()
    for item in PANEL+EDGE:
        n=item["length"]
        stock=controls(item,"full")[1]
        for width,ref in ((512,stock),(1024,load(f"widescratch_{n}")),(2048,load(f"singleprefix_{n}"))):
            tag=f"prefixcli_{n}_{width}"
            path=Path(f"bench/m5_stream_cuda_{tag}.json")
            if path.exists() or not owner:
                row=load(tag)
            else:
                from check_m5_cuda_sparseprobe import capture
                row=capture(owner,item,4,True,exe=EXE,overlap=True,cli=True,cap=256,
                            blocks=64,amix=4096,grouped=True,prefix_rows=width)
                row.update(binary=binary,prefix_rows=width)
            if (row["binary"]!=binary or row["prefix_rows"]!=width or not 0<row["peak_mib"]<29000
                    or any(row[k]!=v for k,v in item.items()) or row["output_sha256"]!=stock["output_sha256"]
                    or any(row[k]!=ref[k] for k in ("slots","choices","misses","digest","generated","output_sha256",
                    "rounds","verified_words","split_sites","wide_forks","blocks","sparse_groups","eos","grouped","amix"))):
                raise ValueError((n,width,row["log"]))
            print(n,width,row["peak_mib"],"matched",flush=True)
            if not path.exists():
                with path.open("x") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                    f.write("\n")
                time.sleep(6)

if __name__=="__main__":
    conflicts()
    if sys.argv[1:]!=["--parser-only"]:
        audit(sys.argv[1] if len(sys.argv)>1 else None)
