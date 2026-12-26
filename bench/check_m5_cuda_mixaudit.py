"""Audit masked vs grouped value bits for both prompt tail and speculative windows."""
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from check_m5_cuda_sparsefit16 import PANEL,load
from check_m5_cuda_fetchrepeat16 import PANEL as EDGE

EXE=Path(".stream-lab/m5_mixaudit.exe")


def run(item,owner):
    n=item["length"]
    ref=load(f"amixfull_{n}_8192")
    tag=f"mixaudit_{n}"
    path=Path(f"bench/m5_stream_cuda_{tag}.json")
    if path.exists() or not owner:
        row=load(tag)
    else:
        from check_m5_cuda_sparsect import capture
        row=capture(owner,item,4,True,exe=EXE,overlap=True,cli=True,cap=256,blocks=64,amix=4096,grouped=True)
        row["binary"]=hashlib.sha256(EXE.read_bytes()).hexdigest()
    s=(Path(".stream-lab/mtptraces")/row["log"]).read_text(errors="replace")
    matches=re.findall(r"m5: mix audit (\d+) (\d+) (\d+)",s)
    expected=[4*row["sparse_groups"]*8*4096,2*row["rounds"]*8*4096,0]
    if (len(matches)!=1 or list(map(int,matches[0]))!=expected or row.get("mix_check",expected)!=expected
            or not row["grouped"] or row["amix"]!=4096 or row["binary"]!=hashlib.sha256(EXE.read_bytes()).hexdigest()
            or not 0<row["peak_mib"]<29000 or any(row[k]!=v for k,v in item.items())
            or any(row[k]!=ref[k] for k in ("slots","choices","misses","generated","digest",
                    "output_sha256","rounds","eos","verified_words","split_sites","wide_forks","blocks","sparse_groups"))):
        raise ValueError((n,matches,expected,row["log"]))
    print(n,expected,flush=True)
    if not path.exists():
        row["mix_check"]=expected
        with path.open("x") as f:
            json.dump(row,f,indent=2,allow_nan=False)
            f.write("\n")
        time.sleep(6)


if __name__=="__main__":
    for item in PANEL+EDGE:
        run(item,sys.argv[1] if len(sys.argv)>1 else None)
