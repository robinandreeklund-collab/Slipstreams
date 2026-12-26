"""Check actual long-reader dispatch before timing against the sparse worker."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_offline import capture
from check_m5_cuda_srvprefix import EXE

def main(owner=None):
    ref = json.loads(Path("bench/m5_stream_cuda_srvprefix_1.json").read_bytes())
    for i, wide in enumerate((True, True, False, False, True)):
        path = Path(f"bench/m5_stream_cuda_srvlong_{i}.json")
        row = json.loads(path.read_bytes()) if path.exists() or not owner else capture(owner,4096,EXE,not wide,wide,i==0)
        if (row["sparse"] == wide or row["wide"] != wide or row["profile"] != (i==0)
                or row["threshold"] != 4096 or not 0 < row["peak_mib"] < 29000
                or row["binary"] != ref["binary"] or row["binary"] != hashlib.sha256(EXE.read_bytes()).hexdigest()
                or row["input_sha256"] != ref["input_sha256"]):
            raise ValueError(("unmatched configuration",i,row["log"]))
        matches = [a["digest"]==b["digest"] and a["length"]==b["length"]
                   for a,b in zip(row["rows"],ref["rows"],strict=True)]
        print(i,wide,row["peak_mib"],matches,[(r["first_ms"],r["rate"]) for r in row["rows"]],flush=True)
        if not path.exists():
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            time.sleep(6)
        if not all(matches):
            raise ValueError(("token mismatch",i,row["log"]))

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv)>1 else None)
