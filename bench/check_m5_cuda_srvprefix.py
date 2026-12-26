"""ABBA fresh text in the server worker. Require exact generated token streams."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from check_m5_cuda_offline import capture, LAB, parser

EXE = LAB / "m5_srvprefix.exe"

def main(owner=None):
    parser(EXE)
    for args in ([], ["--ids","no-file"], ["--spec","--mix-group","--amix-from","4096",
                 "--spec-fixed","1","--copy-min","0","--no-long-read","--batch-max","256"]):
        p = subprocess.run([str(EXE),"no-model","--sparse-ids",*args],capture_output=True,timeout=10)
        if p.returncode != 2 or b"--sparse-ids" not in p.stderr:
            raise ValueError((args,p.returncode,p.stderr[:150]))
    ref = json.loads(Path("bench/m5_stream_cuda_offline_1.json").read_bytes())
    for i, sparse in enumerate((False, True, True, False)):
        path = Path(f"bench/m5_stream_cuda_srvprefix_{i}.json")
        row = json.loads(path.read_bytes()) if path.exists() or not owner else capture(owner,4096,EXE,sparse)
        if (row["sparse"] != sparse or row["threshold"] != 4096 or not 0 < row["peak_mib"] < 29000
                or row["binary"] != hashlib.sha256(EXE.read_bytes()).hexdigest()
                or row["input_sha256"] != ref["input_sha256"] or any(
                    a[k] != b[k] for a,b in zip(row["rows"],ref["rows"],strict=True)
                    for k in (("length","digest") if sparse else ("length","digest","choices","misses","fetch_bytes")))):
            raise ValueError(("unmatched output",i,row["log"]))
        print(i,sparse,row["peak_mib"],[(r["first_ms"],r["rate"],r["fetch_bytes"]) for r in row["rows"]],flush=True)
        if not path.exists():
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            time.sleep(6)

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv)>1 else None)
