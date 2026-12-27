"""Two independent development panels, reversed sweep order, natural EOS."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_offline import capture

EXE=Path(".stream-lab/m5_shorttail27.exe")
ARMS=((16,0),(8,0),(4,0),(16,4))

def main(owner=None):
    binary=hashlib.sha256(EXE.read_bytes()).hexdigest()
    arms={arm:[] for arm in ARMS}
    for cross in (False,True):
        tag="shortcross27_2" if cross else "shortseed27_1"
        ref=json.loads(Path(f"bench/m5_stream_cuda_{tag}.json").read_bytes())
        for seed,tail in (reversed(ARMS) if cross else ARMS):
            path=Path(f"bench/m5_stream_cuda_shorttail27_{int(cross)}_{seed}_{tail}.json")
            row=json.loads(path.read_bytes()) if path.exists() or not owner else capture(
                owner,4096,EXE,wide=True,select=True,early=True,trace=True,pressure="8",
                blocks=64,split=True,grid=32,credit=116,rotate=0,tail=tail,
                scratch=True,natural=True,short=True,shortpass=2,seed=seed,cross=cross)
            if (row["binary"]!=binary or row["seed"]!=seed or row["tail"]!=tail or row["cross"]!=cross
                    or not 0<row["peak_mib"]<29000
                    or any(row[k]!=ref[k] for k in ("pressure","slots","threshold","sparse","wide",
                        "early","profile","split","blocks","guard_mode","limit","grid","credit","rotate",
                        "short","shortpass","input_sha256","scratch","saved_bytes"))):
                raise ValueError(("configuration",row["log"]))
            for a,b in zip(row["rows"],ref["rows"],strict=True):
                if (any(a[k]!=b[k] for k in ("task","length","logits","digest","generated","choices","eos"))
                        or ((seed,tail)==(16,0) and (a["short_bytes"]!=b["short_bytes"] or a["misses"]!=b["misses"]))):
                    raise ValueError(("unmatched output",a["task"],row["log"]))
            arms[seed,tail].extend(row["rows"])
            print(cross,seed,tail,row["peak_mib"],[r["rate"] for r in row["rows"]],flush=True)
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
              "above100",sum(r["rate"]>100 for r in a),"decode GB",sum(r["fetch_bytes"] for r in a)/1e9)

if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else None)
