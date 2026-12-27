"""ABBA scratch allocations at 82 slots/layer. Match both cold orders to archived controls."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_offline import capture

EXE=Path(".stream-lab/m5_widearena27.exe")

def main(owner=None):
    binary=hashlib.sha256(EXE.read_bytes()).hexdigest()
    for i,(rotate,scratch) in enumerate(((5,False),(5,True),(0,True),(0,False))):
        ref=json.loads(Path(f"bench/m5_stream_cuda_wide82rotate_{rotate}_1.json").read_bytes())
        path=Path(f"bench/m5_stream_cuda_widearena27_{i}.json")
        row=json.loads(path.read_bytes()) if path.exists() or not owner else capture(
            owner,4096,EXE,wide=True,select=True,early=True,trace=True,pressure="8",
            blocks=64,split=True,grid=32,credit=116,rotate=rotate,scratch=scratch)
        if (row["binary"]!=binary or row["scratch"]!=scratch or row["saved_bytes"]!=98107392*scratch
                or not 0<row["idle_mib"]<row["peak_mib"]<29000
                or any(row[k]!=ref[k] for k in ("pressure","slots","threshold","sparse","wide",
                    "early","profile","split","blocks","guard_mode","limit","grid","credit","rotate",
                    "input_sha256","transfers","sites"))):
            raise ValueError(("unmatched configuration",row["log"]))
        for a,b in zip(row["rows"],ref["rows"],strict=True):
            if any(a[k]!=b[k] for k in ("length","digest","logits","choices","misses","fetch_bytes","wide_bytes")):
                raise ValueError(("unmatched control",row["log"]))
        print(i,rotate,scratch,row["idle_mib"],row["peak_mib"],[r["rate"] for r in row["rows"]],flush=True)
        if not path.exists():
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            time.sleep(6)

if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else None)
