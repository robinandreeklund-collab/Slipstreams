"""ABCCBA with complementary language panels, verifying exact greedy outputs."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_offline import capture

EXE=Path(".stream-lab/m5_shortgate27.exe")

def main(owner=None):
    binary=hashlib.sha256(EXE.read_bytes()).hexdigest()
    arms={g:[] for g in (0,30,50)}
    for cross in (False,True):
        ref=json.loads(Path(f"bench/m5_stream_cuda_shortfull27_{int(cross)}_8.json").read_bytes())
        for gate in ((50,30,0) if cross else (0,30,50)):
            path=Path(f"bench/m5_stream_cuda_shortgate27_{int(cross)}_{gate}.json")
            row=json.loads(path.read_bytes()) if path.exists() or not owner else capture(
                owner,4096,EXE,wide=True,select=True,early=True,trace=True,pressure="8",
                blocks=64,split=True,grid=32,credit=116,rotate=0,gate=gate,
                scratch=True,natural=True,short=True,shortpass=2,seed=16,cross=cross)
            if (row["binary"]!=binary or row["gate"]!=gate or not 0<row["peak_mib"]<29000
                    or any(row[k]!=ref[k] for k in ("pressure","slots","threshold","sparse","wide",
                        "early","profile","split","blocks","guard_mode","limit","grid","credit","rotate",
                        "short","shortpass","input_sha256","scratch","saved_bytes","seed","cross"))):
                raise ValueError(("configuration",row["log"]))
            for a,b in zip(row["rows"],ref["rows"],strict=True):
                if (any(a[k]!=b[k] for k in ("task","length","logits","digest","generated","eos"))
                        or (not gate and any(a[k]!=b[k] for k in ("short_bytes","misses","choices")))):
                    raise ValueError(("unmatched output",a["task"],row["log"]))
            arms[gate].extend(row["rows"])
            print(cross,gate,sum(r["narrow"] for r in row["rows"]),[r["rate"] for r in row["rows"]],flush=True)
            if not path.exists():
                with path.open("x") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                    f.write("\n")
                time.sleep(6)
    for gate,a in arms.items():
        seconds=sum((r["generated"]-1)/r["rate"] for r in a)
        ttft=sum(r["first_ms"] for r in a)/len(a)
        print(gate,"pooled",sum(r["generated"]-1 for r in a)/seconds,"min",min(r["rate"] for r in a),
              "mean TTFT",ttft,"mean seconds",seconds/len(a)+ttft/1000,
              "above100",sum(r["rate"]>100 for r in a),"decode GB",sum(r["fetch_bytes"] for r in a)/1e9)

if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else None)
