"""Profile forked decode only. Timestamp kernels perturb the schedule."""
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_mtptrace import capture, KEYS


def load(tag):
    return json.loads(Path("bench/m5_stream_cuda_"+tag+".json").read_bytes())


def run(owner):
    modes = ["fork16","forkfull"]
    rows = {m:[] for m in modes}
    for i,key in enumerate(KEYS):
        for mode in (modes if i%2==0 else reversed(modes)):
            capture(key,owner,"fixedcredit",0,mode)
            row = load(f"{mode}_{key}_0")
            ref = load(f"{'fit16' if mode=='fork16' else 'fixedtime'}_{key}_{0 if i%2 else 1}")
            if ref["arm"]!="fixedcredit" or any(row[k]!=ref[k] for k in
                    ("input_sha256","output_sha256","generated","choices","misses","slots","task")):
                raise ValueError(f"drift: {mode} {key}")
            rows[mode].append(row)
            print(key,mode,row["widths"],flush=True)
            time.sleep(5)
    if len({r["binary"] for data in rows.values() for r in data})!=1:
        raise ValueError("build drift")
    result = {}
    for mode,data in rows.items():
        total = {k:sum(r["fork_ns"][k] for r in data) for k in data[0]["fork_ns"]}
        result[mode] = dict(totals=total,generated=sum(r["generated"] for r in data),
                            side_misses=sum(w["misses"] for r in data for w in r["widths"].values()),
                            exposed_fraction=total["exposed"]/total["fetch"],
                            overlap_fraction=total["overlap"]/total["fetch"])
    return result


if __name__=="__main__":
    report = run(sys.argv[1])
    print(report)
    with Path("bench/m5_stream_cuda_forkprofile.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
