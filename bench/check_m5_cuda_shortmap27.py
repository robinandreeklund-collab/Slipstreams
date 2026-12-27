"""Diagnostic verifier counters. Compare to uninstrumented server runs, no speed claims."""
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from check_m5_cuda_offline import capture, LAB

EXE=LAB/"m5_shortmap27.exe"

def main(owner=None):
    binary=hashlib.sha256(EXE.read_bytes()).hexdigest()
    for cross in (False,True):
        for gb in ("8","20"):
            key=f"{int(cross)}_{gb}"
            ref=json.loads(Path(f"bench/m5_stream_cuda_shortstamp27_{key}.json").read_bytes())
            path=Path(f"bench/m5_stream_cuda_shortmap27_{key}.json")
            if path.exists() or not owner:
                row=json.loads(path.read_bytes())
            else:
                row=capture(owner,4096,EXE,wide=True,select=True,early=True,trace=True,pressure=gb,
                    blocks=64,split=True,grid=32,credit=116,rotate=0,
                    scratch=True,natural=True,short=True,shortpass=2,seed=16,cross=cross)
                log=(LAB/"mtptraces"/row["log"]).read_text(errors="replace")
                for i,r in enumerate(row["rows"]):
                    for tag in ("mask","duo27"):
                        lines=re.findall(rf"^{tag}_row {i} ([0-9 ]+)$",log,re.M)
                        r[tag]=[list(map(int,t.split())) for t in lines]
            if (row["binary"]!=binary or not 0<row["peak_mib"]<29000
                    or any(row[k]!=ref[k] for k in ("pressure","slots","threshold","sparse","wide",
                        "early","profile","split","blocks","guard_mode","limit","grid","credit","rotate",
                        "short","shortpass","input_sha256","scratch","saved_bytes","seed","cross"))):
                raise ValueError(("configuration",row["log"]))
            for a,b in zip(row["rows"],ref["rows"],strict=True):
                if any(a[k]!=b[k] for k in ("task","length","logits","digest","generated","choices","eos",
                        "short_bytes","misses","fetch_bytes")):
                    raise ValueError(("unmatched trace",a["task"],row["log"]))
                events=sum(t[1] for t in b["stamps"])
                misses=sum(t[0]*t[1] for t in b["stamps"])
                for tag,groups in (("mask",1024),("duo27",2048)):
                    ticks=a[tag]
                    if (len(ticks)!=28 or sum(t[2] for t in ticks)!=misses):
                        raise ValueError(("missing layers",tag,a["task"]))
                    for li,(index,n,m,active,fill,restore,remaining,resident) in enumerate(ticks):
                        if (li!=index or n*28!=events or not 0<=fill<=active<=n*20*groups
                                or not 0<=restore<=min(m,resident) or not restore<=remaining<=restore*groups
                                or fill+remaining>m*groups or resident>512):
                            raise ValueError(("invalid demand",tag,li,ticks[li]))
                for x,y in zip(a["mask"],a["duo27"],strict=True):
                    if (x[:3]!=y[:3] or x[7]!=y[7] or not x[3]<=y[3]<=2*x[3]
                            or not x[4]<=y[4]<=2*x[4] or y[6]<2*x[6]):
                        raise ValueError(("group monotonicity",x,y))
            for tag,groups in (("mask",1024),("duo27",2048)):
                records=[t for a in row["rows"] for t in a[tag]]
                dense=sum(t[2] for t in records)*3342336
                skip=sum(t[2]*groups-t[4] for t in records)*(1572864//groups)
                repair=sum(t[6] for t in records)*(1572864//groups)
                print(key,tag,"dense GB",dense/1e9,"gross %",100*skip/dense,
                      "net %",100*(skip-repair)/dense,flush=True)
            if not path.exists():
                with path.open("x") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                    f.write("\n")
                time.sleep(6)

if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else None)
