"""Rotate first requests and match every permutation to a control at 2320 or 2378 slots."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_offline import capture
from check_m5_cuda_widecapacity27 import EXE

def main(owner=None,compact=False,larger=False):
    mode,limit,tag=("wide80x16",16384,"widerotate16") if compact else ("residentfull",29000,"widerotate27")
    if larger:
        if compact:
            raise ValueError("8 GB sweep uses full-device guard")
        tag="wide82rotate"
    runs={0:[],1:[]}
    ref=json.loads(Path(f"bench/m5_stream_cuda_widecapacity27_{2 if larger else 1}.json").read_bytes())
    binary=hashlib.sha256(EXE.read_bytes()).hexdigest()
    outputs={r["length"]:r for r in ref["rows"]}
    for rotate in (4,5,0,1,2,3):
        lengths=[2052,2054,2499,2560,2112,2305]
        pair={}
        for arm in ((0,1) if rotate%2==0 else (1,0)):
            grid,credit=(32,116) if arm else (64,0)
            path=Path(f"bench/m5_stream_cuda_{tag}_{rotate}_{arm}.json")
            row=json.loads(path.read_bytes()) if path.exists() or not owner else capture(
                owner,4096,EXE,wide=True,select=True,early=True,trace=True,pressure=ref["pressure"],
                blocks=64,split=True,grid=grid,credit=credit,rotate=rotate,guard16=compact)
            if (row["credit"]!=credit or row["grid"]!=grid or row["rotate"]!=rotate
                    or row["binary"]!=binary or binary!=ref["binary"]
                    or row["guard_mode"]!=mode or row["limit"]!=limit
                    or (compact and row["idle_mib"]>=1900)
                    or not 0<row["idle_mib"]<row["peak_mib"]<limit
                    or [r["length"] for r in row["rows"]]!=lengths[rotate:]+lengths[:rotate]
                    or any(row[k]!=ref[k] for k in ("pressure","slots","threshold","sparse","wide",
                            "early","profile","split","blocks"))):
                raise ValueError(("configuration",row["log"]))
            if larger:
                prior=json.loads(Path(f"bench/m5_stream_cuda_widerotate27_{rotate}_{arm}.json").read_bytes())
                if prior["input_sha256"]!=row["input_sha256"]:
                    raise ValueError("cross-capacity inputs")
                for previous in prior["rows"]:
                    outputs.setdefault(previous["length"],previous)
            for r in row["rows"]:
                expected=outputs.setdefault(r["length"],r)
                if any(r[k]!=expected[k] for k in ("digest","logits","choices")):
                    raise ValueError(("output mismatch",r["length"],row["log"]))
            runs[arm].append(row)
            pair[arm]=row
            if len(pair)==2 and pair[0]["input_sha256"]!=pair[1]["input_sha256"]:
                raise ValueError("fixture mismatch")
            print(rotate,arm,row["peak_mib"],[r["rate"] for r in row["rows"]],flush=True)
            if not path.exists():
                with path.open("x") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                    f.write("\n")
                time.sleep(6)

    arms=[[r for d in runs[arm] for r in d["rows"]] for arm in (0,1)]
    for arm,rows in enumerate(arms):
        rates=[r["rate"] for r in rows]
        print(tag,arm,"pooled",len(rows)/sum(1/v for v in rates),"min",min(rates),
              "above100",sum(v>100 for v in rates),"peak",max(d["peak_mib"] for d in runs[arm]),
              "mean TTFT",sum(r["first_ms"] for r in rows)/len(rows),
              "wide GB",sum(r["wide_bytes"] for r in rows)/6e9,
              "decode GB",sum(r["fetch_bytes"] for r in rows)/6e9)
    print("wins",sum(b["rate"]>a["rate"] for a,b in zip(*arms,strict=True)))

if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else None)
