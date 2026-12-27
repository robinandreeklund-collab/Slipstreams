"""Compare complete replies under natural EOS, counting generated IDs including EOS."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_offline import capture

EXE=Path(".stream-lab/m5_wideeos27.exe")

def main(owner=None,extended=False):
    tag="wideend27" if extended else "wideeos27"
    binary=hashlib.sha256(EXE.read_bytes()).hexdigest()
    outputs={}
    arms={0:[],1:[]}
    for i,(rotate,arm) in enumerate(((5,0),(5,1),(0,1),(0,0))):
        ref=json.loads(Path(f"bench/m5_stream_cuda_wide82rotate_{rotate}_{arm}.json").read_bytes())
        path=Path(f"bench/m5_stream_cuda_{tag}_{i}.json")
        row=json.loads(path.read_bytes()) if path.exists() or not owner else capture(
            owner,4096,EXE,wide=True,select=True,early=True,trace=True,pressure="8",
            blocks=64,split=True,grid=ref["grid"],credit=ref["credit"],rotate=rotate,
            scratch=True,natural=True,extended=extended)
        if (row["binary"]!=binary or not row["scratch"] or row["saved_bytes"]!=98107392
                or not 0<row["idle_mib"]<row["peak_mib"]<29000
                or any(row[k]!=ref[k] for k in ("pressure","slots","threshold","sparse","wide",
                    "early","profile","split","blocks","guard_mode","limit","grid","credit","rotate"))):
            raise ValueError(("unmatched configuration",row["log"]))
        if i%2 and previous!=row["input_sha256"]:
            raise ValueError("fixture mismatch")
        previous=row["input_sha256"]
        if extended:
            prior=json.loads(Path(f"bench/m5_stream_cuda_wideeos27_{i}.json").read_bytes())
            for a,b in zip(row["rows"],prior["rows"],strict=True):
                if a["prefix1024"]!=b["digest"] or (b["eos"] and a["generated"]!=b["generated"]):
                    raise ValueError(("prefix mismatch",a["length"],row["log"]))
        for a,b in zip(row["rows"],ref["rows"],strict=True):
            control=outputs.setdefault(a["length"],a)
            if (a["length"]!=b["length"] or a["logits"]!=b["logits"]
                    or (a["generated"]>=256 and a["prefix256"]!=b["digest"])
                    or any(a[k]!=control[k] for k in ("digest","generated","choices","eos"))
                    or (not a["eos"] and a["generated"]!=(1536 if extended else 1024))):
                raise ValueError(("unmatched output",a["length"],row["log"]))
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
              "above100",sum(r["rate"]>100 for r in a))
    print("wins",sum(b["rate"]>a["rate"] for a,b in zip(arms[0],arms[1],strict=True)))

if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else None)
