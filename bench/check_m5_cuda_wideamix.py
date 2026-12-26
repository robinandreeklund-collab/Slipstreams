"""ABBA grouped attention with the default wide reader. Compare within reader only."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_offline import capture
from check_m5_cuda_srvprefix import EXE

def main(owner=None):
    ref = json.loads(Path("bench/m5_stream_cuda_srvlong_0.json").read_bytes())
    control = None
    for i, t in enumerate((8192,4096,4096,8192)):
        path = Path(f"bench/m5_stream_cuda_wideamix_{i}.json")
        row = json.loads(path.read_bytes()) if path.exists() or not owner else capture(owner,t,EXE,wide=True)
        control = control or row
        if (row["sparse"] or not row["wide"] or row["profile"]
                or row["threshold"] != t or not 0 < row["peak_mib"] < 29000
                or row["binary"] != ref["binary"] or row["binary"] != hashlib.sha256(EXE.read_bytes()).hexdigest()
                or row["input_sha256"] != ref["input_sha256"]):
            raise ValueError(("unmatched configuration",i,row["log"]))
        matches = [a["digest"]==b["digest"] and all(a[k]==c[k] for k in
                   ("length","digest","logits","misses","choices","fetch_bytes"))
                   for a,b,c in zip(row["rows"],ref["rows"],control["rows"],strict=True)]
        print(i,t,row["peak_mib"],matches,[(r["first_ms"],r["rate"]) for r in row["rows"]],flush=True)
        if not path.exists():
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            time.sleep(6)
        if not all(matches):
            raise ValueError(("unmatched wide control",i,row["log"]))

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv)>1 else None)
