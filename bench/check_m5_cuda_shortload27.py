"""ABCCBA with complementary language panels, verifying exact greedy outputs."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_offline import capture

EXE=Path(".stream-lab/m5_shortload27.exe")

def main(owner=None):
    binary=hashlib.sha256(EXE.read_bytes()).hexdigest()
    arms={g:[] for g in (0,4,17)}
    for cross in (False,True):
        ref=json.loads(Path(f"bench/m5_stream_cuda_shortgrid27_{int(cross)}_24.json").read_bytes())
        for tile in ((17,4,0) if cross else (0,4,17)):
            path=Path(f"bench/m5_stream_cuda_shortload27_{int(cross)}_{tile}.json")
            row=json.loads(path.read_bytes()) if path.exists() or not owner else capture(
                owner,4096,EXE,wide=True,select=True,early=True,trace=True,pressure="8",
                blocks=64,split=True,grid=24,tile=tile,credit=116,rotate=0,gate=0,
                scratch=True,natural=True,short=True,shortpass=2,seed=16,cross=cross)
            if (row["binary"]!=binary or row["gate"]!=0 or row["tile"]!=tile or not 0<row["peak_mib"]<29000
                    or any(row[k]!=ref[k] for k in ("pressure","slots","threshold","sparse","wide",
                        "early","profile","split","blocks","guard_mode","limit","grid","credit","rotate",
                        "short","shortpass","input_sha256","scratch","saved_bytes","seed","cross"))):
                raise ValueError(("configuration",row["log"]))
            for a,b in zip(row["rows"],ref["rows"],strict=True):
                if (any(a[k]!=b[k] for k in ("task","length","logits","digest","generated","eos"))
                        or any(a[k]!=b[k] for k in ("short_bytes","misses","choices","fetch_bytes"))):
                    raise ValueError(("unmatched output",a["task"],row["log"]))
            arms[tile].extend(row["rows"])
            print(cross,tile,sum(r["narrow"] for r in row["rows"]),[r["rate"] for r in row["rows"]],flush=True)
            if not path.exists():
                with path.open("x") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                    f.write("\n")
                time.sleep(6)
    for tile,a in arms.items():
        seconds=sum((r["generated"]-1)/r["rate"] for r in a)
        ttft=sum(r["first_ms"] for r in a)/len(a)
        print(tile,"pooled",sum(r["generated"]-1 for r in a)/seconds,"min",min(r["rate"] for r in a),
              "mean TTFT",ttft,"mean seconds",seconds/len(a)+ttft/1000,
              "above100",sum(r["rate"]>100 for r in a),"decode GB",sum(r["fetch_bytes"] for r in a)/1e9)

if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else None)
