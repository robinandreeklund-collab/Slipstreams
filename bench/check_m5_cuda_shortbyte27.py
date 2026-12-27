"""Audit partial W2 fills against GPU demand and include final repairs in comparisons."""
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from check_m5_cuda_offline import capture, LAB


def main(owner=None,reverse=False,four=False,wide=False,eight=False,gated=False,compact=False,desktop=False,multi=False):
    layers=(0,1,2,4) if four else (2,4)
    tag="shortfour27" if four else "shortbyte27"
    if wide:
        if not four:
            raise ValueError("wide pilot requires four layers")
        tag="widefour27"
    if eight:
        if not wide or not four:
            raise ValueError("eight-layer pilot requires long prompts")
        layers=(0,1,2,3,4,5,8,27)
        tag="wideeight27"
    if gated:
        if not eight:
            raise ValueError("gated pilot requires eight layers")
        tag="gateeight16" if compact else "gateeight27"
    if compact and not gated:
        raise ValueError("invalid compact configuration")
    if desktop:
        if gated or compact or not eight:
            raise ValueError("invalid desktop pilot")
        tag="fulleight27"
    exe=LAB/"m5_gateeight27.exe" if gated else LAB/f"m5_{tag}.exe"
    binary=hashlib.sha256(exe.read_bytes()).hexdigest()
    if multi:
        if not (gated and compact):
            raise ValueError("multilingual replay requires gated 16 GiB")
        tag="multieight16"
    arms={0:[],1:[]}
    order=((0,1),(0,0),(1,0),(1,1)) if reverse else ((0,2),(1,2),(0,0),(0,1),(1,1),(1,0))
    for i,(panel,mode) in enumerate(order,start=6 if reverse else 0):
        reference=f"widemap27_{panel}" if wide else f"shortmap27_{panel}_8"
        if desktop:
            reference=f"fullmap27_{panel}"
        if gated:
            reference=f"gatemap{16 if compact else 27}_{panel}"
        if multi:
            reference=f"multimap16_{panel}"
        ref=json.loads(Path(f"bench/m5_stream_cuda_{reference}.json").read_bytes())
        path=Path(f"bench/m5_stream_cuda_{tag}_{i}.json")
        if path.exists() or not owner:
            row=json.loads(path.read_bytes())
        else:
            row=capture(owner,4096,exe,wide=True,select=True,early=True,trace=True,pressure="20" if desktop else "7.6" if compact else "8",guard16=compact,gate=50 if gated else None,
                blocks=64,split=True,grid=32,credit=116,rotate=4*panel if multi else 5 if wide and not panel else 0,byte_mode=mode,multi=multi,
                scratch=True,natural=True,short=not wide,shortpass=None if wide else 2,seed=None if wide else 16,cross=bool(panel) and not wide)
            log=(LAB/"mtptraces"/row["log"]).read_text(errors="replace")
            for j,r in enumerate(row["rows"]):
                records=re.findall(rf"^repair27 {j} (\d+) (\d+) (\d+) (\d+) (\d+) ([\d.]+)$",log,re.M)
                r["repair"]=[list(map(int,t[:-1])) for t in records]
                r["repair_ms"]=float(records[0][-1]) if records else 0
        if (row["binary"]!=binary or row["byte_mode"]!=mode or not 0<row["peak_mib"]<row["limit"] or (compact and not 0<row["idle_mib"]<2100)
                or any(row[k]!=ref[k] for k in ("gate","pressure","slots","threshold","sparse","wide",
                    "early","profile","split","blocks","guard_mode","limit","grid","credit","rotate",
                    "short","shortpass","input_sha256","scratch","saved_bytes","seed","cross"))):
            raise ValueError(("configuration",row["log"]))
        saved=0
        for a,b in zip(row["rows"],ref["rows"],strict=True):
            if (any(a[k]!=b[k] for k in ("length","logits","digest","generated","choices","eos",
                    "wide_bytes" if wide else "short_bytes","misses","fetch_bytes")) or a.get("task")!=b.get("task") or (gated and any(a[k]!=b[k] for k in ("rounds","narrow")))
                    or len(a["repair"])!=len(layers)*bool(mode)
                    or (a["repair_ms"]>0)!=bool(mode)):
                raise ValueError(("mismatch",a["length"],row["log"]))
            if mode:
                for li,t in zip(layers,a["repair"],strict=True):
                    x=b["duo27"][li]
                    expected=x[:3]+([x[4],x[6]] if mode==2 else [0,0])
                    if t!=expected:
                        raise ValueError(("demand",t,expected,row["log"]))
                    saved+=(2048*x[2]-x[4]-x[6])*768
        if mode!=2:
            arms[mode].extend(row["rows"])
        print(i,mode,row["peak_mib"],saved/1e9,"GB net",sum(r["repair_ms"] for r in row["rows"]),flush=True)
        if not path.exists():
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            time.sleep(6)
    for mode,a in arms.items():
        # Server prints rate at request finalization, after the repair. Count it once.
        seconds=sum((r["generated"]-1)/r["rate"] for r in a)
        ttft=sum(r["first_ms"] for r in a)/len(a)
        repair=sum(r["repair_ms"] for r in a)/len(a)
        print(mode,"pooled",sum(r["generated"]-1 for r in a)/seconds,"min",min(r["rate"] for r in a),
              "mean TTFT",ttft,"repair ms",repair,"mean seconds",seconds/len(a)+ttft/1000)

    return arms

if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else None)
