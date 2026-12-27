"""Natural-EOS short chat panel with eight development tasks, matched ABBA."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_offline import capture
from check_m5_cuda_wideeos27 import EXE

def main(owner=None):
    binary=hashlib.sha256(EXE.read_bytes()).hexdigest()
    outputs={}
    arms={0:[],1:[]}
    for i,(rotate,arm) in enumerate(((0,0),(0,1),(4,1),(4,0))):
        ref=json.loads(Path(f"bench/m5_stream_cuda_wideeos27_{i}.json").read_bytes())
        path=Path(f"bench/m5_stream_cuda_shortchat27_{i}.json")
        row=json.loads(path.read_bytes()) if path.exists() or not owner else capture(
            owner,4096,EXE,wide=True,select=True,early=True,trace=True,pressure="8",
            blocks=64,split=True,grid=ref["grid"],credit=ref["credit"],rotate=rotate,
            scratch=True,natural=True,short=True)
        if (row["binary"]!=binary or not row["short"] or row["rotate"]!=rotate or row["transfers"]
                or not 0<row["idle_mib"]<row["peak_mib"]<29000 or len(row["rows"])!=8
                or len({r["task"] for r in row["rows"]})!=8
                or any(row[k]!=ref[k] for k in ("pressure","slots","threshold","sparse","wide",
                    "early","profile","split","blocks","guard_mode","limit","grid","credit","binary",
                    "scratch","saved_bytes"))):
            raise ValueError(("unmatched configuration",row["log"]))
        if i%2 and previous!=row["input_sha256"]:
            raise ValueError("fixture mismatch")
        previous=row["input_sha256"]
        for a in row["rows"]:
            control=outputs.setdefault(a["task"],a)
            if (not 0<a["length"]<384 or a["short_bytes"]<=0
                    or any(a[k]!=control[k] for k in ("length","logits","digest","generated","choices","eos"))
                    or (not a["eos"] and a["generated"]!=512)):
                raise ValueError(("unmatched output",a["task"],row["log"]))
        arms[arm].extend(row["rows"])
        print(i,arm,row["peak_mib"],[(r["generated"],r["eos"],r["rate"]) for r in row["rows"]],flush=True)
        if not path.exists():
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            time.sleep(6)
    for arm,a in arms.items():
        seconds=sum((r["generated"]-1)/r["rate"] for r in a)
        ttft=sum(r["first_ms"] for r in a)/len(a)
        print(arm,"pooled",sum(r["generated"]-1 for r in a)/seconds,"min",min(r["rate"] for r in a),
              "mean TTFT",ttft,"mean seconds",seconds/len(a)+ttft/1000,"EOS",sum(r["eos"] for r in a),
              "above100",sum(r["rate"]>100 for r in a),"read GB",sum(r["short_bytes"] for r in a)/2e9,
              "write GB",sum(r["fetch_bytes"] for r in a)/2e9)
    print("wins",sum(b["rate"]>a["rate"] for a,b in zip(arms[0],arms[1],strict=True)))

if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else None)
