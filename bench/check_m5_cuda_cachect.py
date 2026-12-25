"""Matched fresh-process crossover on the audited buffered reader."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_exacttail import LAB, capture
from report_m5_cuda_cachect import eos, trials, verify, load


def run(owner):
    binary=eos()
    exe=LAB/"m5_fileread.exe"
    misses,logs={},set()
    for tag,ref,i,k,balanced in trials():
        if hashlib.sha256(exe.read_bytes()).hexdigest()!=binary:
            raise ValueError("changed executable")
        path=Path(f"bench/m5_stream_cuda_{tag}.json")
        if path.exists():
            row=load(tag)
        else:
            row=capture(owner,i,True,exe=exe,pre_side=True,timing="compact",split=True,balanced=balanced)
            row.update(binary=binary,index=i,position=k,slots=2262 if balanced else 1885,
                       telemetry_fields=ref["telemetry_fields"])
        verify(row,ref,binary,i,k,balanced,misses,logs)
        print(tag,row["slots"],row["decode"],row["peak_mib"],flush=True)
        if not path.exists():
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            time.sleep(6)


if __name__=="__main__":
    run(sys.argv[1])
