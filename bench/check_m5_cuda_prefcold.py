"""Fresh-process prefill, no tracing or cache policy, matched audited outputs."""
import hashlib
import json
from pathlib import Path
import sys
import time

from check_m5_cuda_exacttail import CASES, LAB, capture


def run(owner, budget, combined=False, *, file_read=False):
    if file_read and not combined:
        raise ValueError("file reader requires combined path")
    tag = "fileread" if file_read else "combined" if combined else "prefaudit"
    series = "readct" if file_read else "comboct" if combined else "prefcold"
    exe = LAB/f"m5_{tag}.exe"
    audit = json.loads(Path(f"bench/m5_stream_cuda_{tag}.json").read_bytes())
    binary = audit["binary"]
    refs = {r["task"]: r for r in audit["rows"] if not r["side"]}
    for j,i in enumerate(CASES):
        control = None
        for k,side in enumerate((False,True,True,False) if j%2==0 else (True,False,False,True)):
            if hashlib.sha256(exe.read_bytes()).hexdigest()!=binary:
                raise ValueError("not the audited build")
            path = Path(f"bench/m5_stream_cuda_{series}{budget}_{i}_{k}.json")
            if path.exists():
                row = json.loads(path.read_bytes())
            else:
                row = capture(owner,i,True,exe=exe,pre_side=side,timing=budget,split=combined and side)
                row.update(binary=binary,budget=budget,index=i,position=k,
                           telemetry_fields="seconds mib sm_mhz mem_mhz temp_c power_w util_pct pcie_gen pcie_width".split())
            if combined:
                import re
                status=(LAB/"mtptraces"/row["log"]).read_text(errors="replace")
                fill=re.findall(r"14848 experts page-locked in host memory \(49\.6 GB\) in ([\d.]+) s",status)
                forks=re.findall(r"wide text forks (\d+)",status)
                sites=re.findall(r"split refill sites (\d+)",status)
                ordered=re.findall(r"file-order experts (\d+)",status)
                if (len(fill)!=1 or not 0<float(fill[0])<row["cold"]-row["prefill"]
                        or ordered!=(["14848"] if side else [])
                        or (side and (len(forks)!=1 or len(sites)!=1 or min(int(forks[0]),int(sites[0]))<28))
                        or (not side and (forks or sites))):
                    raise ValueError(f"unmatched combined CLI log {path}")
                evidence=dict(fill_s=float(fill[0]),wide_forks=int(forks[0]) if forks else 0,
                              split_sites=int(sites[0]) if sites else 0,file_order=bool(ordered))
                if file_read:
                    reader=re.findall(r"file-read experts (\d+)",status)
                    if reader!=(["14848"] if side else []):
                        raise ValueError(f"unmatched reader log {path}")
                    evidence["file_read"]=bool(reader)
                if path.exists() and row["evidence"]!=evidence:
                    raise ValueError(f"combined evidence drift {path}")
                row["evidence"]=evidence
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
