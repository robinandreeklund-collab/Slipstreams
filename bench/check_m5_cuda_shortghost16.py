"""Guarded 16 GiB comparison, 78 expert slots per layer, ABBA within each panel."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_offline import capture
EXE=Path(".stream-lab/m5_shortghost27.exe")

def main(owner=None):
    binary=hashlib.sha256(EXE.read_bytes()).hexdigest()
    arms={0:[],464:[]}
    for cross in (False,True):
        previous={}
        for i,ghost in enumerate((464,0,0,464) if cross else (0,464,464,0)):
            ref=json.loads(Path(f"bench/m5_stream_cuda_shortgate16_{int(cross)}_{1 if cross else 0}.json").read_bytes())
            path=Path(f"bench/m5_stream_cuda_shortghost16_{int(cross)}_{i}.json")
            row=json.loads(path.read_bytes()) if path.exists() or not owner else capture(
                owner,4096,EXE,wide=True,select=True,early=True,trace=True,pressure="7.6",
                blocks=64,split=True,grid=32,credit=116,rotate=0,ghost=ghost,gate=0,guard16=True,
                scratch=True,natural=True,short=True,shortpass=2,seed=16,cross=cross)
            if (row["ghost"]!=ghost or row["binary"]!=binary or row["pressure"]!="7.6" or row["slots"]!=2262
                    or row["guard_mode"]!="balanced16" or row["limit"]!=16384
                    or not 0<row["idle_mib"]<2100 or not 0<row["peak_mib"]<16384
                    or any(row[k]!=ref[k] for k in ("threshold","sparse","wide","gate",
                        "early","profile","split","blocks","grid","credit","rotate",
                        "short","shortpass","input_sha256","scratch","saved_bytes","seed","cross"))):
                raise ValueError(("configuration",row["log"]))
            prev=previous.setdefault(ghost,row)
            for a,b,c in zip(row["rows"],ref["rows"],prev["rows"],strict=True):
                if (any(a[k]!=b[k] for k in ("task","length","logits","digest","generated","choices","eos","rounds","narrow"))
                        or (not ghost and any(a[k]!=b[k] for k in ("short_bytes","misses","fetch_bytes")))
                        or any(a[k]!=c[k] for k in ("short_bytes","misses","fetch_bytes"))):
                    raise ValueError(("unmatched output",a["task"],row["log"]))
            arms[ghost].extend(row["rows"])
            print(cross,i,ghost,row["peak_mib"],[r["rate"] for r in row["rows"]],flush=True)
            if not path.exists():
                with path.open("x") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                    f.write("\n")
                time.sleep(6)
    for ghost,a in arms.items():
        seconds=sum((r["generated"]-1)/r["rate"] for r in a)
        ttft=sum(r["first_ms"] for r in a)/len(a)
        print(ghost,"pooled",sum(r["generated"]-1 for r in a)/seconds,"min",min(r["rate"] for r in a),
              "mean TTFT",ttft,"mean seconds",seconds/len(a)+ttft/1000,
              "above100",sum(r["rate"]>100 for r in a),"decode GB",sum(r["fetch_bytes"] for r in a)/2e9)

if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else None)
