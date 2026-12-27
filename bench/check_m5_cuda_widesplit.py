"""Full-device ABBA split refill under cache pressure with the default wide reader. Compare within reader only."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_offline import capture
EXE = Path(".stream-lab/m5_widesplit.exe")

def main(owner=None):
    ref = json.loads(Path("bench/m5_stream_cuda_widepressure_8.2.json").read_bytes())
    control = ref
    t = 4096
    mode = 2
    blocks=64
    for i,split in enumerate((False,True,True,False)):
        select = mode > 0
        path = Path(f"bench/m5_stream_cuda_widesplit_{i}.json")
        row = json.loads(path.read_bytes()) if path.exists() or not owner else capture(owner,t,EXE,wide=True,select=select,early=mode==2,trace=True,pressure="8.2",blocks=blocks,split=split)
        if bool(row['transfers']) != select: raise ValueError('wrong fetch mode')
        if (row["sparse"] or not row["wide"] or row["profile"]
                or row["pressure"]!="8.2" or row["split"]!=split or row["blocks"]!=blocks or row["threshold"] != t or not 0 < row["peak_mib"] < 29000
                or row["early"] != (mode==2) or row["binary"] != hashlib.sha256(EXE.read_bytes()).hexdigest()
                or row["input_sha256"] != ref["input_sha256"]):
            raise ValueError(("unmatched configuration",i,row["log"]))
        matches = [a["digest"]==b["digest"] and all(a[k]==c[k] for k in
                   ("length","digest","logits","choices","misses","fetch_bytes","wide_bytes"))
                   for a,b,c in zip(row["rows"],ref["rows"],control["rows"],strict=True)]
        print(i,[r["wide_bytes"] for r in row["rows"]],row["peak_mib"],matches,[(r["first_ms"],r["rate"]) for r in row["rows"]],flush=True)
        if not path.exists():
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            time.sleep(6)
        if not all(matches):
            raise ValueError(("unmatched wide control",i,row["log"]))

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv)>1 else None)
