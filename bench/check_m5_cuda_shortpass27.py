"""Compare unchanged and one-pass reads with exact digest checks."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_offline import capture
EXE=Path(".stream-lab/m5_shortpass27.exe")

def main(owner=None):
    rejected=set()
    for i,rotate,mode in ((1,0,0),(1,0,1),(1,0,2),(2,4,2),(2,4,1),(2,4,0)):
        if mode in rejected: continue
        ref=json.loads(Path(f"bench/m5_stream_cuda_shortchat27_{i}.json").read_bytes())
        path=Path(f"bench/m5_stream_cuda_shortpass27_{i}_{mode}.json")
        row=json.loads(path.read_bytes()) if path.exists() or not owner else capture(
            owner,4096,EXE,wide=True,select=True,early=True,trace=True,pressure="8",
            blocks=64,split=True,grid=32,credit=116,rotate=rotate,
            scratch=True,natural=True,short=True,shortpass=mode)
        if (row["binary"]!=hashlib.sha256(EXE.read_bytes()).hexdigest() or row["shortpass"]!=mode
                or not 0<row["peak_mib"]<29000 or len(row["transfers"])!=0
                or any(row[k]!=ref[k] for k in ("pressure","slots","threshold","sparse","wide",
                    "early","profile","split","blocks","guard_mode","limit","grid","credit",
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
            if mode==0: raise ValueError("control drift")
            rejected.add(mode)
        if owner:
            time.sleep(6)

if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else None)
