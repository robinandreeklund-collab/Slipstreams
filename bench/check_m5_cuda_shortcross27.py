"""Cross-check the other eight development prompts. Same binary for seed comparison."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_offline import capture
from check_m5_cuda_shortseed27 import EXE

def main(owner=None):
    outputs={}
    arms={0:[],1:[],2:[]}
    for i,arm in enumerate((0,1,2,2,1,0)):
        rotate=0 if i<3 else 4
        exe=EXE if arm else Path(".stream-lab/m5_shortpass27.exe")
        seed=(None,0,16)[arm]
        mode=2 if arm else 0
        path=Path(f"bench/m5_stream_cuda_shortcross27_{i}.json")
        row=json.loads(path.read_bytes()) if path.exists() or not owner else capture(
            owner,4096,exe,wide=True,select=True,early=True,trace=True,pressure="8",
            blocks=64,split=True,grid=32,credit=116,rotate=rotate,
            scratch=True,natural=True,short=True,shortpass=mode,seed=seed,cross=True)
        if (row["binary"]!=hashlib.sha256(exe.read_bytes()).hexdigest() or row["seed"]!=seed
                or row["rotate"]!=rotate or row["shortpass"]!=mode or not row["cross"]
                or not 0<row["peak_mib"]<29000 or len(row["rows"])!=8 or row["slots"]!=2378):
            raise ValueError(("configuration",row["log"]))
        if i%3==0: fixture=row["input_sha256"]
        if fixture!=row["input_sha256"]: raise ValueError("input drift")
        for a in row["rows"]:
            b=outputs.setdefault(a["task"],a)
            if any(a[k]!=b[k] for k in ("length","logits","digest","generated","choices","eos")):
                raise ValueError(("output mismatch",a["task"],row["log"]))
        arms[arm].extend(row["rows"])
        print(i,arm,row["peak_mib"],[r["rate"] for r in row["rows"]],flush=True)
        if not path.exists():
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            time.sleep(6)
    for arm,a in arms.items():
        seconds=sum((r["generated"]-1)/r["rate"] for r in a)
        ttft=sum(r["first_ms"] for r in a)/len(a)
        print(arm,"pooled",sum(r["generated"]-1 for r in a)/seconds,"min",min(r["rate"] for r in a),
              "mean TTFT",ttft,"mean seconds",seconds/len(a)+ttft/1000,
              "above100",sum(r["rate"]>100 for r in a),"EOS",sum(r["eos"] for r in a))

if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else None)
