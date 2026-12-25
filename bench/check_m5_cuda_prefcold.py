"""Fresh-process prefill, no tracing or cache policy, matched audited outputs."""
import hashlib
import json
from pathlib import Path
import sys
import time

from check_m5_cuda_exacttail import CASES, LAB, capture


def run(owner, budget):
    exe = LAB/"m5_prefaudit.exe"
    audit = json.loads(Path("bench/m5_stream_cuda_prefaudit.json").read_bytes())
    binary = audit["binary"]
    refs = {r["task"]: r for r in audit["rows"] if not r["side"]}
    for j,i in enumerate(CASES):
        control = None
        for k,side in enumerate((False,True,True,False) if j%2==0 else (True,False,False,True)):
            if hashlib.sha256(exe.read_bytes()).hexdigest()!=binary:
                raise ValueError("not the audited build")
            path = Path(f"bench/m5_stream_cuda_prefcold{budget}_{i}_{k}.json")
            if path.exists():
                row = json.loads(path.read_bytes())
            else:
                row = capture(owner,i,True,exe=exe,pre_side=side,timing=budget)
                row.update(binary=binary,budget=budget,index=i,position=k,
                           telemetry_fields="seconds mib sm_mhz mem_mhz temp_c power_w util_pct pcie_gen pcie_width".split())
            ref = refs[row["task"]]
            if ((row["binary"],row["budget"],row["index"],row["position"],row["side"]) != (binary,budget,i,k,side)
                    or any(row[x]!=ref[x] for x in ("choices","output_sha256","prompt"))
                    or (budget=="full" and row["misses"]!=ref["misses"])):
                raise ValueError(f"unmatched audit {path}")
            if k==0:
                control = row
            if any(row[x]!=control[x] for x in ("task","n","misses")):
                raise ValueError(f"unmatched control {path}")
            print(budget,i,k,side,row["prefill"],row["cold"],row["peak_mib"],flush=True)
            if not path.exists():
                with path.open("x") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                    f.write("\n")
                time.sleep(6)


if __name__=="__main__":
    run(sys.argv[1],"full")
