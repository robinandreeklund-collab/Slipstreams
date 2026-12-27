"""Diagnostic verifier counters. Compare to uninstrumented server runs, no speed claims."""
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from check_m5_cuda_offline import capture, LAB

EXE=LAB/"m5_shortrounds27.exe"

def main(owner=None):
    binary=hashlib.sha256(EXE.read_bytes()).hexdigest()
    for cross in (False,True):
        for gb in ("8","20"):
            key=f"{int(cross)}_{gb}"
            ref=json.loads(Path(f"bench/m5_stream_cuda_shortfull27_{key}.json").read_bytes())
            path=Path(f"bench/m5_stream_cuda_shortrounds27_{key}.json")
            if path.exists() or not owner:
                row=json.loads(path.read_bytes())
            else:
                row=capture(owner,4096,EXE,wide=True,select=True,early=True,trace=True,pressure=gb,
                    blocks=64,split=True,grid=32,credit=116,rotate=0,
                    scratch=True,natural=True,short=True,shortpass=2,seed=16,cross=cross)
                log=(LAB/"mtptraces"/row["log"]).read_text(errors="replace")
                for i,r in enumerate(row["rows"]):
                    ticks=re.findall(rf"^round27 {i} (\d+) (\d+) (\d+) (\d+) (\d+) ([\d.]+)$",log,re.M)
                    r["rounds"]=[[int(x) for x in t[:-1]]+[float(t[-1])] for t in ticks]
            if (row["binary"]!=binary or not 0<row["peak_mib"]<29000
                    or any(row[k]!=ref[k] for k in ("pressure","slots","threshold","sparse","wide",
                        "early","profile","split","blocks","guard_mode","limit","grid","credit","rotate",
                        "short","shortpass","input_sha256","scratch","saved_bytes","seed","cross"))):
                raise ValueError(("configuration",row["log"]))
            for a,b in zip(row["rows"],ref["rows"],strict=True):
                ticks=a["rounds"]
                if (any(a[k]!=b[k] for k in ("task","length","logits","digest","generated","choices","eos",
                        "short_bytes","misses","fetch_bytes")) or not ticks
                        or any(n!=i or w!=2 or not 1<=k<=w or not 0<=m<=c or ms<=0
                               for i,(n,w,k,m,c,ms) in enumerate(ticks))
                        or sum(t[3] for t in ticks)!=a["misses"] or sum(t[4] for t in ticks)!=a["choices"]
                        or not a["generated"]-1<=sum(t[2] for t in ticks)<=a["generated"]):
                    raise ValueError(("unmatched trace",a["task"],ticks[:1],ticks[-1:],row["log"]))
                print(gb,a["task"],len(ticks),*[tuple(round(sum(t[k] for t in part)/len(part),2)
                     for k in (2,3,5)) for part in (ticks[:4],ticks[4:])],flush=True)
            if not path.exists():
                with path.open("x") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                    f.write("\n")
                time.sleep(6)

if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else None)
