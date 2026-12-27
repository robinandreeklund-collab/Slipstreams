"""Full-device cache sweep with fixed 32 blocks and resident hit credit 116."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_offline import capture

EXE=Path(".stream-lab/m5_widecapacity27.exe")

def main(owner=None):
    ref=json.loads(Path("bench/m5_stream_cuda_widecombo27_1.json").read_bytes())
    binary=hashlib.sha256(EXE.read_bytes()).hexdigest()
    controls={"7.6":ref}
    for i,gb in enumerate(("7.6","7.8","8","8.2","8.2","8","7.8","7.6")):
        path=Path(f"bench/m5_stream_cuda_widecapacity27_{i}.json")
        row=json.loads(path.read_bytes()) if path.exists() or not owner else capture(
            owner,4096,EXE,wide=True,select=True,early=True,trace=True,
            pressure=gb,blocks=64,split=True,grid=32,credit=116)
        if (row["pressure"]!=gb or row["slots"]!=int(float(gb)*1e9//(29*3342336))*29
                or row["binary"]!=binary or not 0<row["idle_mib"]<row["peak_mib"]<29000
                or any(row[k]!=ref[k] for k in ("guard_mode","limit","grid","credit","threshold","sparse",
                    "wide","early","profile","split","sites","blocks","input_sha256"))):
            raise ValueError(("unmatched configuration",i,row["log"]))
        control=controls.setdefault(gb,row)
        for a,b,c in zip(row["rows"],ref["rows"],control["rows"],strict=True):
            if (any(a[k]!=b[k] for k in ("length","digest","logits","choices"))
                    or any(a[k]!=c[k] for k in ("misses","fetch_bytes","wide_bytes"))):
                raise ValueError(("unmatched control",i,row["log"]))
        print(i,gb,row["peak_mib"],[r["rate"] for r in row["rows"]],flush=True)
        if not path.exists():
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            time.sleep(6)

if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else None)
