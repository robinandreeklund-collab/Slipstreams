"""Separate full-device cache pressure measurements from guarded 16 GiB runs."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_offline import capture
from check_m5_cuda_widesplit import EXE

def main(owner=None, compact=False):
    ref = json.loads(Path("bench/m5_stream_cuda_widesplit_1.json").read_bytes())
    mode,limit,tag = ("balanced16",16384,"wideguard16") if compact else ("residentfull",29000,"wide76")
    binary = hashlib.sha256(EXE.read_bytes()).hexdigest()
    control = None
    for i,split in enumerate((False,True,True,False)):
        path = Path(f"bench/m5_stream_cuda_{tag}_{i}.json")
        row = json.loads(path.read_bytes()) if path.exists() or not owner else capture(
            owner,4096,EXE,wide=True,select=True,early=True,trace=True,
            pressure="7.6",blocks=64,split=split,guard16=compact)
        if ((compact and not 0<row["idle_mib"]<2100) or row["guard_mode"]!=mode or row["limit"]!=limit or not 0<row["peak_mib"]<limit
                or row["pressure"]!="7.6" or row["slots"]!=2262 or row["threshold"]!=4096
                or row["sparse"] or not row["wide"] or not row["early"] or row["profile"]
                or row["split"]!=split or bool(row["sites"])!=split or row["blocks"]!=64
                or row["binary"]!=binary or binary!=ref["binary"]
                or row["input_sha256"]!=ref["input_sha256"] or len(row["rows"])!=4):
            raise ValueError(("unmatched configuration",i,row["log"]))
        control = control or row
        for a,b,c in zip(row["rows"],ref["rows"],control["rows"],strict=True):
            if (any(a[k]!=b[k] for k in ("length","digest","logits","choices"))
                    or any(a[k]!=c[k] for k in ("misses","fetch_bytes","wide_bytes"))):
                raise ValueError(("unmatched control",i,row["log"]))
        print(tag,i,row["peak_mib"],[(r["first_ms"],r["rate"]) for r in row["rows"]],flush=True)
        if not path.exists():
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            time.sleep(6)

if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else None)
