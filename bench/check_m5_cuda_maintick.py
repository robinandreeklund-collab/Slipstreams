"""Instrumented CUDA graphs only. Individual phases include timer launch overhead."""
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from check_m5_cuda_sparsefit16 import PANEL,load

EXE=Path(".stream-lab/m5_maintick.exe")
FIELDS="setup_routed setup_other attn_routed gdp_routed attn_other gdp_other mixer_write shared_dense join_wait routed_write dense_other".split()


def profile(item,i,owner):
    n=item["length"]
    ref=load(f"sparsefetchfull_{n}")
    tag=f"maintick_{n}_{i}"
    path=Path(f"bench/m5_stream_cuda_{tag}.json")
    binary=hashlib.sha256(EXE.read_bytes()).hexdigest()
    if path.exists() or not owner:
        row=load(tag)
    else:
        from check_m5_cuda_sparseprobe import capture,DIR
        row=capture(owner,item,4,False,exe=EXE,overlap=True,cli=True,cap=256,blocks=64)
        row["binary"]=binary
    text=(Path(".stream-lab/mtptraces")/row["log"]).read_text(errors="replace")
    matches=re.findall(r"m5: maintick (\d+) (\d+) (\d+) (\d+)",text)
    if row["binary"]!=binary or not 0<row["peak_mib"]<29000 or any(row[k]!=ref[k] for k in (
            "input_sha256","choices","misses","generated","output_sha256","rounds","eos",
            "verified_words","slots","split_sites","wide_forks","blocks","sparse_groups")):
        raise ValueError("unmatched control")
    ticks={}
    for j,(key,(idx,count,ns,bad)) in enumerate(zip(FIELDS,matches,strict=True)):
        if int(idx)!=j or int(bad) or int(count)%row["rounds"] or bool(int(ns))!=bool(int(count)):
            raise ValueError((key,matches))
        ticks[key]=[int(count)//row["rounds"],int(ns)]
    c=[v[0] for v in ticks.values()]
    if c[0]!=28 or c[2]+c[3]!=28 or c[4]+c[5]!=c[1] or c[6]!=sum(c[:2]) or c[7:10]!=[28]*3:
        raise ValueError(c)
    if ticks!=row.get("ticks",ticks):
        raise ValueError("log drift")
    row["ticks"]=ticks
    print(n,i,c,[round(v[1]/row["rounds"]/1e6,3) for v in ticks.values()],flush=True)
    if not path.exists():
        with path.open("x") as f:
            json.dump(row,f,indent=2,allow_nan=False)
            f.write("\n")
        time.sleep(6)


if __name__=="__main__":
    for i in range(2):
        for item in PANEL[::1-2*i]:
            profile(item,i,sys.argv[1] if len(sys.argv)>1 else None)
