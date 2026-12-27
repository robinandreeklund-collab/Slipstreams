"""Profile confidence calibration on GPU. Trace timings are diagnostic only."""
import json
from pathlib import Path
import re
import sys
import time
from check_m5_cuda_offline import capture, LAB
import hashlib

EXE=LAB/"m5_widebins27.exe"

def bins(row):
    log=(LAB/"mtptraces"/row["log"]).read_text(errors="replace")
    matches=re.findall(r"m5: spec round at \d+: mtp ([01]) drafts \([^)]+\), ([01]) stood, conf ([\d.]+) .*?, ([\d.]+) ms",log)
    if len(matches)!=sum(r["rounds"] for r in row["rows"]):
        raise ValueError(("round count",len(matches),row["log"]))
    counts={}
    for width,kept,confidence,ms in matches:
        if kept>width or not 0<=float(confidence)<=1 or float(ms)<=0:
            raise ValueError("invalid round")
        key=f"{width}:{min(9,int(float(confidence)*10))}"
        values=counts.setdefault(key,[0,0,0])
        values[0]+=1
        values[1]+=int(kept)
        values[2]+=round(float(ms)*100)
    if sum(v[0] for k,v in counts.items() if k.startswith("0:"))!=sum(r["narrow"] for r in row["rows"]):
        raise ValueError("width mismatch")
    return counts

def main(owner=None):
    for i,gate in enumerate((0,50)):
        ref=json.loads(Path(f"bench/m5_stream_cuda_widegate16_{i}.json").read_bytes())
        path=Path(f"bench/m5_stream_cuda_widebins16_{gate}.json")
        if path.exists() or not owner:
            row=json.loads(path.read_bytes())
        else:
            row=capture(owner,4096,EXE,wide=True,select=True,early=True,trace=True,pressure="7.6",
                        blocks=64,split=True,grid=32,credit=116,rotate=5,
                        scratch=True,natural=True,gate=gate,guard16=True)
            row["bins"]=bins(row)
        if (row["binary"]!=hashlib.sha256(EXE.read_bytes()).hexdigest()
                or any(row[k]!=ref[k] for k in ("input_sha256","gate","guard_mode","limit","slots","rotate"))
                or not 0<row["peak_mib"]<16384):
            raise ValueError("configuration")
        for a,b in zip(row["rows"],ref["rows"],strict=True):
            if any(a[k]!=b[k] for k in ("length","digest","logits","generated","eos","rounds","narrow","fetch_bytes","choices")):
                raise ValueError("reference mismatch")
        if sum(v[0] for v in row["bins"].values())!=sum(r["rounds"] for r in row["rows"]):
            raise ValueError("incomplete bins")
        for k,(n,kept,cs) in sorted(row["bins"].items()):
            print(gate,k,n,round(kept/n,3),round(cs/100/n,2),flush=True)
        if not path.exists():
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            time.sleep(6)

if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else None)
