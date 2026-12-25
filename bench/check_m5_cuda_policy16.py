"""Mirrored MTP crossover on the same binary under the 16 GiB guard."""
from pathlib import Path
import hashlib
import json
import sys
from check_m5_cuda_policy import run, LAB

if __name__=="__main__":
    prior = json.loads(Path("bench/m5_stream_cuda_policyfull_0.json").read_bytes())
    if prior["binary"]!=hashlib.sha256((LAB/"m5_resident_policy.exe").read_bytes()).hexdigest():
        raise ValueError("budget comparison binary drift")
    report = run(sys.argv[1],small=True)
    print(report)
    with Path("bench/m5_stream_cuda_policy16.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
