"""Diagnostic only. Stop at the first panel if wide prefill changes logits."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_offline import capture
from check_m5_cuda_wideeos27 import EXE

def main(owner=None):
    for i,rotate in ((1,0),(2,4)):
        ref=json.loads(Path(f"bench/m5_stream_cuda_shortchat27_{i}.json").read_bytes())
        path=Path(f"bench/m5_stream_cuda_shortwide27_{i}.json")
        row=json.loads(path.read_bytes()) if path.exists() or not owner else capture(
            owner,4096,EXE,wide=True,select=True,early=True,trace=True,pressure="8",
            blocks=64,split=True,grid=32,credit=116,rotate=rotate,
            scratch=True,natural=True,short=True,wide96=True)
        if (row["binary"]!=hashlib.sha256(EXE.read_bytes()).hexdigest() or not row["wide96"]
                or not 0<row["peak_mib"]<29000 or len(row["transfers"])!=8
                or any(row[k]!=ref[k] for k in ("pressure","slots","threshold","sparse","wide",
                    "early","profile","split","blocks","guard_mode","limit","grid","credit","binary",
                    "scratch","saved_bytes","input_sha256","short","rotate"))):
            raise ValueError(("unmatched configuration",row["log"]))
        match=[]
        for a,b in zip(row["rows"],ref["rows"],strict=True):
            if a["task"]!=b["task"] or a["length"]!=b["length"]:
                raise ValueError("input drift")
            match.append([a["logits"]==b["logits"],a["digest"]==b["digest"]])
            print(a["task"],match[-1],b["first_ms"],a["first_ms"],flush=True)
        if not path.exists():
            row["matched_logits_output"]=match
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
        if not all(all(x) for x in match):
            print("REJECT: prefill or generation drift")
            return
        if owner:
            time.sleep(6)

if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else None)
