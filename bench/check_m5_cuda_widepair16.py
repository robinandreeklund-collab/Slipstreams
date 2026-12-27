"""Counterbalance MTP per request under the same GPU clocks and memory budget."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_offline import capture, LAB

EXE=LAB/"m5_widepair27.exe"

def main(owner=None):
    binary=hashlib.sha256(EXE.read_bytes()).hexdigest()
    pairs={}
    for i,(rotate,seed) in enumerate(((0,0),(0,50),(4,50),(4,0))):
        path=Path(f"bench/m5_stream_cuda_widepair16_{i}.json")
        row=json.loads(path.read_bytes()) if path.exists() or not owner else capture(
            owner,4096,EXE,wide=True,select=True,early=True,trace=True,pressure="7.6",
            blocks=64,split=True,grid=32,credit=116,rotate=rotate,
            scratch=True,natural=True,gate=seed,guard16=True,multi=True)
        refs={g:json.loads(Path(f"bench/m5_stream_cuda_widemulti16_{j}.json").read_bytes())
              for g,j in ((0,3 if rotate else 0),(50,2 if rotate else 1))}
        if (row["binary"]!=binary or row["gate"]!=seed or len(row["rows"])!=8
                or not 0<row["idle_mib"]<2100 or not 0<row["peak_mib"]<16384
                or any(row[k]!=refs[0][k] for k in ("input_sha256","guard_mode","limit","blocks",
                    "split","early","slots","pressure","credit","grid","rotate","saved_bytes"))):
            raise ValueError("configuration")
        for j,r in enumerate(row["rows"]):
            gate=50-seed if j%4 in (1,2) else seed
            ref=refs[gate]["rows"][j]
            if (r["threshold_pct"]!=gate or any(r[k]!=ref[k] for k in
                    ("length","digest","logits","generated","eos","rounds","narrow","choices"))):
                raise ValueError(("mismatch",i,j))
            pairs.setdefault((rotate,j),{})[gate]=r
        print(i,seed,row["peak_mib"],[r["rate"] for r in row["rows"]],flush=True)
        if not path.exists():
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            time.sleep(6)
    for gate in (0,50):
        a=[p[gate] for p in pairs.values()]
        seconds=sum((r["generated"]-1)/r["rate"] for r in a)
        ttft=sum(r["first_ms"] for r in a)/len(a)
        print(gate,"pooled",sum(r["generated"]-1 for r in a)/seconds,"min",min(r["rate"] for r in a),
              "mean TTFT",ttft,"mean seconds",seconds/len(a)+ttft/1000,
              "above100",sum(r["rate"]>100 for r in a),"decode GB",sum(r["fetch_bytes"] for r in a)/2e9)
    print("wins",sum(p[50]["rate"]>p[0]["rate"] for p in pairs.values()))

if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else None)
