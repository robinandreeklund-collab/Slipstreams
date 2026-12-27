"""Audit dense demand, then replay on four selected layers. Offline long prompts."""
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from check_m5_cuda_offline import capture, LAB
from check_m5_cuda_shortbyte27 import main as compare

def profile(owner,gated=False,compact=False,desktop=False,multi=False):
    exe=LAB/"m5_widemap27.exe"
    tag="widemap27"
    if gated:
        exe=LAB/"m5_gatemap27.exe"
        tag="gatemap16" if compact else "gatemap27"
    if desktop:
        if gated or compact:
            raise ValueError("desktop pilot is fixed-depth")
        exe=LAB/"m5_fullmap27.exe"
        tag="fullmap27"
    binary=hashlib.sha256(exe.read_bytes()).hexdigest()
    if multi:
        if not (gated and compact):
            raise ValueError("multilingual replay requires gated 16 GiB")
        tag="multimap16"
    for panel,rotate in enumerate((0,4) if multi else (5,0)):
        ref=json.loads(Path(f"bench/m5_stream_cuda_wideeos27_{panel+1}.json").read_bytes())
        if desktop:
            ref=json.loads(Path(f"bench/m5_stream_cuda_widefull27_{panel*3}.json").read_bytes())
            if ref["gate"]!=0 or ref["slots"]!=5974:
                raise ValueError("desktop reference")
        if gated:
            baseline="widemulti16" if multi else "widegate16"
            control=json.loads(Path(f"bench/m5_stream_cuda_{baseline}_{panel+1}.json").read_bytes())
            if control["gate"]!=50 or control["rotate"]!=rotate:
                raise ValueError("gated reference")
            if compact:
                ref=control
        path=Path(f"bench/m5_stream_cuda_{tag}_{panel}.json")
        if path.exists() or not owner:
            row=json.loads(path.read_bytes())
        else:
            row=capture(owner,4096,exe,wide=True,select=True,early=True,trace=True,pressure="20" if desktop else "7.6" if compact else "8",guard16=compact,gate=50 if gated else None,
                blocks=64,split=True,grid=32,credit=116,rotate=rotate,scratch=True,natural=True,multi=multi)
            log=(LAB/"mtptraces"/row["log"]).read_text(errors="replace")
            for j,r in enumerate(row["rows"]):
                for group_tag in ("mask","duo27"):
                    lines=re.findall(rf"^{group_tag}_row {j} ([0-9 ]+)$",log,re.M)
                    r[group_tag]=[list(map(int,t.split())) for t in lines]
        if (row["binary"]!=binary or not 0<row["peak_mib"]<row["limit"] or (compact and not 0<row["idle_mib"]<2100)
                or any(row[k]!=ref[k] for k in ("pressure","slots","threshold","sparse","wide",
                    "early","profile","split","blocks","guard_mode","limit","grid","credit","rotate",
                    "input_sha256","scratch","saved_bytes"))):
            raise ValueError(("configuration",row["log"]))
        if gated and row["gate"]!=50:
            raise ValueError("gate mismatch")
        if len(row["rows"])!=(8 if multi else 6):
            raise ValueError("panel size")
        for idx,(a,b) in enumerate(zip(row["rows"],ref["rows"],strict=True)):
            fields=("length","logits","digest","generated","eos")
            if not gated or compact:
                fields+=("choices","wide_bytes","misses","fetch_bytes")
            if any(a[k]!=b[k] for k in fields):
                raise ValueError(("reference drift",a["length"],row["log"]))
            rounds=a["rounds"] if gated else a["choices"]//570
            narrow=a["narrow"] if gated else 0
            if (rounds*570-narrow*280!=a["choices"] or
                    (gated and any(a[k]!=control["rows"][idx][k] for k in ("rounds","narrow","choices")))):
                raise ValueError("verification schedule drift")
            for group_tag,groups in (("mask",1024),("duo27",2048)):
                ticks=a[group_tag]
                if len(ticks)!=28 or not 0<=a["misses"]-sum(t[2] for t in ticks)<=10*rounds:
                    raise ValueError(("invalid layer totals",tag,a["length"]))
                for li,(index,n,m,active,fill,restore,remaining,resident) in enumerate(ticks):
                    if (li!=index or n!=rounds or not 0<=fill<=active<=(n*20-narrow*10)*groups
                            or not 0<=restore<=min(m,resident) or not restore<=remaining<=restore*groups
                            or fill+remaining>m*groups or resident>512):
                        raise ValueError(("invalid demand",tag,li,ticks[li]))
            for x,y in zip(a["mask"],a["duo27"],strict=True):
                if (x[:3]!=y[:3] or x[7]!=y[7] or not x[3]<=y[3]<=2*x[3]
                        or not x[4]<=y[4]<=2*x[4] or y[6]<2*x[6]):
                    raise ValueError(("group monotonicity",x,y))
        print("verified demand",panel,row["peak_mib"],flush=True)
        if not path.exists():
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            time.sleep(6)

if __name__=="__main__":
    owner=sys.argv[1] if len(sys.argv)>1 else None
    profile(owner)
    compare(owner,four=True,wide=True)
