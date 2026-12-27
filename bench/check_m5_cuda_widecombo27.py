"""Compare the combined grid + cache policy at 2262 slots. Never mix budgets."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_offline import capture

EXE = Path(".stream-lab/m5_widecombo27.exe")

def main(owner=None,compact=False):
    mode,limit,tag = ("balanced16",16384,"widecombo16") if compact else ("residentfull",29000,"widecombo27")
    binary = hashlib.sha256(EXE.read_bytes()).hexdigest()
    for i,arm in enumerate((0,1,1,0,1,0,0,1)):
        credit,grid = (116,32) if arm else (0,64)
        ref=json.loads(Path(f"bench/m5_stream_cuda_widehit27_{arm}.json").read_bytes())
        path=Path(f"bench/m5_stream_cuda_{tag}_{i}.json")
        row=json.loads(path.read_bytes()) if path.exists() or not owner else capture(
            owner,4096,EXE,wide=True,select=True,early=True,trace=True,
            pressure="7.6",blocks=64,split=True,grid=grid,credit=credit,guard16=compact)
        if (row["credit"]!=credit or row["grid"]!=grid or row["guard_mode"]!=mode
                or row["limit"]!=limit or not 0<row["peak_mib"]<limit
                or not 0<row["idle_mib"]<row["peak_mib"] or (compact and row["idle_mib"]>=2100)
                or row["binary"]!=binary or row["scratch"] is not None
                or any(row[k]!=ref[k] for k in ("pressure","slots","threshold","sparse","wide","early",
                       "profile","split","sites","blocks","input_sha256","transfers"))):
            raise ValueError(("unmatched configuration",i,row["log"]))
        for a,b in zip(row["rows"],ref["rows"],strict=True):
            if any(a[k]!=b[k] for k in ("length","digest","logits","choices","misses","fetch_bytes","wide_bytes")):
                raise ValueError(("unmatched output or transfers",i,row["log"]))
        print(tag,i,arm,row["peak_mib"],[r["rate"] for r in row["rows"]],flush=True)
        if not path.exists():
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            time.sleep(6)

if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else None)
