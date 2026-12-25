"""Audit the standalone CLI with and without split W2 transfer."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_exacttail import CASES,LAB,capture,verify


def run(owner):
    exe=LAB/"m5_halfaudit.exe"
    binary=hashlib.sha256(exe.read_bytes()).hexdigest()
    prior=json.loads(Path("bench/m5_stream_cuda_prefaudit.json").read_bytes())["rows"]
    ref={r["task"]:r for r in prior if r["side"]}
    rows=[]
    for i in CASES:
        for split in (False,True):
            path=Path(f"bench/m5_stream_cuda_halfaudit_{i}_{int(split)}.json")
            if path.exists():
                row=json.loads(path.read_bytes())
            else:
                row=capture(owner,i,True,exe=exe,pre_side=True,split=split)
                row.update(binary=binary,side=True,split=split)
            old=ref[row["task"]]
            if not row["side"] or row["split"]!=split or row["binary"]!=binary or any(row[k]!=old[k] for k in
                    ("digest","misses","choices","entries","output_sha256","prompt")):
                raise ValueError("unmatched routing")
            if split and row["misses"]!=rows[-1]["misses"]:
                raise ValueError("unmatched misses")
            rows.append(row)
            print(row["task"],split,row["peak_mib"],flush=True)
            if not path.exists():
                with path.open("x") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                    f.write("\n")
                time.sleep(5)
    verify(owner,rows)
    if binary!=hashlib.sha256(exe.read_bytes()).hexdigest():
        raise ValueError("binary drift")
    with Path("bench/m5_stream_cuda_halfaudit.json").open("x") as f:
        json.dump(dict(binary=binary,rows=rows),f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    run(sys.argv[1])
