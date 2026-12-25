import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_exacttail import LAB, capture
from report_m5_cuda_keeplong import trials,check,load,eos


def run(owner,budget):
    eos(budget)
    misses,logs={},set()
    for tag,i,k,keep in trials(budget):
        name="promptkeep" if keep else "fileread"
        exe=LAB/f"m5_{name}.exe"
        binary=load(name)["binary"]
        if hashlib.sha256(exe.read_bytes()).hexdigest()!=binary:
            raise ValueError("binary drift")
        path=Path(f"bench/m5_stream_cuda_{tag}.json")
        if path.exists():
            r=load(tag)
        else:
            r=capture(owner,i,True,exe=exe,pre_side=True,split=True,retain=True if keep else None,
                      timing=budget,balanced=budget=="compact",docs=True)
            r.update(binary=binary,index=i,position=k,retain=keep,budget=budget,
                     telemetry_fields=load("readctfull_1_1")["telemetry_fields"])
        check(r,i,k,keep,budget,misses,logs)
        print(tag,keep,r["decode"],r["peak_mib"],flush=True)
        if not path.exists():
            with path.open("x") as f:
                json.dump(r,f,indent=2,allow_nan=False)
                f.write("\n")
            time.sleep(6)


if __name__=="__main__":
    run(sys.argv[1],"full")
