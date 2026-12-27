"""Compare complete replies under natural EOS, counting generated IDs including EOS."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_offline import capture

EXE=Path(".stream-lab/m5_widegate27.exe")

def main(owner=None,reverse=False,control=0,full=False,extended=False):
    if extended and (full or control or reverse):
        raise ValueError('unexpected extended comparison')
    if full and (reverse or control):
        raise ValueError("unexpected full comparison")
    exe=EXE.with_name("m5_widefull27.exe") if full else EXE
    gb,slots,guard,limit=("20",5974,"residentfull",29000) if full else ("7.6",2262,"balanced16",16384)
    if control not in (0,30):
        raise ValueError(control)
    binary=hashlib.sha256(exe.read_bytes()).hexdigest()
    arms={control:[],50:[]}
    order=((5,50),(5,0),(0,0),(0,50)) if reverse else ((5,0),(5,50),(0,50),(0,0))
    tag="widegate16" if control==0 else "widethirty16"
    if full:
        tag="widefull27"
    ref_tag="wideend27" if extended else "wideeos27"
    if extended:
        tag="wideend16"
    for i,(rotate,arm) in enumerate(order,start=4 if reverse else 0):
        arm=arm or control
        ref=json.loads(Path(f"bench/m5_stream_cuda_{ref_tag}_{1 if rotate else 2}.json").read_bytes())
        path=Path(f"bench/m5_stream_cuda_{tag}_{i}.json")
        row=json.loads(path.read_bytes()) if path.exists() or not owner else capture(
            owner,4096,exe,wide=True,select=True,early=True,trace=True,pressure=gb,
            blocks=64,split=True,grid=32,credit=116,rotate=rotate,
            scratch=True,natural=True,gate=arm,guard16=not full,extended=extended)
        if (row["binary"]!=binary or row["pressure"]!=gb or row["slots"]!=slots
                or row["guard_mode"]!=guard or row["limit"]!=limit or row["gate"]!=arm
                or not 0<row["idle_mib"]<row["peak_mib"]<limit or (not full and row["idle_mib"]>=2100)
                or any(row[k]!=ref[k] for k in ("threshold","sparse","wide","input_sha256",
                    "early","profile","split","blocks","grid","credit","rotate","scratch","saved_bytes"))):
            raise ValueError(("unmatched configuration",row["log"]))
        for a,b in zip(row["rows"],ref["rows"],strict=True):
            if (any(a[k]!=b[k] for k in ("length","logits","generated","digest","eos"))
                    or (not arm and a["choices"]!=b["choices"])):
                raise ValueError(("unmatched output",a["length"],row["log"]))
        if full:
            prior=json.loads(Path(f"bench/m5_stream_cuda_widegate16_{i}.json").read_bytes())
            for a,b in zip(row["rows"],prior["rows"],strict=True):
                if any(a[k]!=b[k] for k in ("rounds","narrow","choices")):
                    raise ValueError(("capacity changed verification",a["length"]))
        if arm==50 and (control or reverse):
            prior=json.loads(Path(f"bench/m5_stream_cuda_widegate16_{1 if rotate else 2}.json").read_bytes())
            for a,b in zip(row["rows"],prior["rows"],strict=True):
                if any(a[k]!=b[k] for k in ("rounds","narrow","misses","choices","fetch_bytes","wide_bytes")):
                    raise ValueError(("gate replay",a["length"]))
        arms[arm].extend(row["rows"])
        print(i,arm,row["peak_mib"],[(r["generated"],r["eos"],r["rate"]) for r in row["rows"]],flush=True)
        if not path.exists():
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            time.sleep(6)
    for arm,a in arms.items():
        seconds=sum((r["generated"]-1)/r["rate"] for r in a)
        ttft=sum(r["first_ms"] for r in a)/len(a)
        print(arm,"pooled",sum(r["generated"]-1 for r in a)/seconds,"min",min(r["rate"] for r in a),
              "mean TTFT",ttft,"mean seconds",seconds/len(a)+ttft/1000,"EOS",sum(r["eos"] for r in a),
              "above100",sum(r["rate"]>100 for r in a),
              "decode GB",sum(r["fetch_bytes"] for r in a)/2e9,
              "prompt tokens per TTFT second",sum(r["length"] for r in a)*1000/(ttft*len(a)))
    print("wins",sum(b["rate"]>a["rate"] for a,b in zip(arms[control],arms[50],strict=True)))

if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else None)
