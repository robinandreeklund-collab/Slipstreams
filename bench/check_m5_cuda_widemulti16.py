"""ABBA on eight new multilingual repository questions with two starting orders."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_offline import capture
from check_m5_cuda_widegate16 import EXE

def main(owner=None,full=False):
    exe=EXE.with_name("m5_widefull27.exe") if full else EXE
    tag="widemultifull" if full else "widemulti16"
    gb,slots,guard,limit=("20",5974,"residentfull",29000) if full else ("7.6",2262,"balanced16",16384)
    binary=hashlib.sha256(exe.read_bytes()).hexdigest()
    arms={0:[],50:[]}
    inputs={}
    outputs={}
    panel=json.loads(Path("bench/m5_stream_widemulti_manifest.json").read_bytes())
    for i,(rotate,gate) in enumerate(((0,0),(0,50),(4,50),(4,0))):
        path=Path(f"bench/m5_stream_cuda_{tag}_{i}.json")
        row=json.loads(path.read_bytes()) if path.exists() or not owner else capture(
            owner,4096,exe,wide=True,select=True,early=True,trace=True,pressure=gb,
            blocks=64,split=True,grid=32,credit=116,rotate=rotate,
            scratch=True,natural=True,gate=gate,guard16=not full,multi=True)
        if (row["binary"]!=binary or row["pressure"]!=gb or row["slots"]!=slots
                or row["guard_mode"]!=guard or row["limit"]!=limit or row["gate"]!=gate
                or not 0<row["idle_mib"]<row["peak_mib"]<limit or (not full and row["idle_mib"]>=2100)
                or row["rotate"]!=rotate or row["grid"]!=32 or row["credit"]!=116
                or not all(row[k] for k in ("split","wide","scratch","early"))
                or inputs.setdefault(rotate,row["input_sha256"])!=row["input_sha256"]):
            raise ValueError(("configuration",row["log"]))
        for r,item in zip(row["rows"],panel[rotate:]+panel[:rotate],strict=True):
            control=outputs.setdefault(item["source"],r)
            if (r["length"]!=item["length"] or (not r["eos"] and r["generated"]!=1024)
                    or any(r[k]!=control[k] for k in ("logits","generated","digest","eos"))):
                raise ValueError(("output mismatch",item["source"],row["log"]))
        if full:
            ref=json.loads(Path(f"bench/m5_stream_cuda_widemulti16_{i}.json").read_bytes())
            if any(row[k]!=ref[k] for k in ("input_sha256","gate","rotate","blocks","threshold","saved_bytes")):
                raise ValueError("cross-budget configuration")
            for r,b in zip(row["rows"],ref["rows"],strict=True):
                if any(r[k]!=b[k] for k in ("length","logits","generated","digest","eos","rounds","narrow","choices")):
                    raise ValueError(("cross-budget drift",r["length"]))
        arms[gate].extend(row["rows"])
        print(i,gate,row["peak_mib"],[r["rate"] for r in row["rows"]],flush=True)
        if not path.exists():
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            time.sleep(6)
    for gate,a in arms.items():
        seconds=sum((r["generated"]-1)/r["rate"] for r in a)
        ttft=sum(r["first_ms"] for r in a)/len(a)
        print(gate,"pooled",sum(r["generated"]-1 for r in a)/seconds,"min",min(r["rate"] for r in a),
              "mean TTFT",ttft,"mean seconds",seconds/len(a)+ttft/1000,"EOS",sum(r["eos"] for r in a),
              "above100",sum(r["rate"]>100 for r in a),"decode GB",sum(r["fetch_bytes"] for r in a)/2e9)
    print("wins",sum(b["rate"]>a["rate"] for a,b in zip(arms[0],arms[50],strict=True)))

if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else None)
