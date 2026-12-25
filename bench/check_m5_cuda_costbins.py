"""Profile fork overlap on the combined CLI against uninstrumented fixed controls."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_warmcli import LAB, launch


from check_m5_cuda_forkdoc import counters
from check_m5_cuda_binsdoc import buckets


def run(owner):
    prefix = "costbins"
    results = {}
    for small,combo in ((False,False),(False,True)):
        budget = "16" if small else "full"
        arm = prefix
        ref = json.loads(Path(f"bench/m5_stream_cuda_costdoc{budget}_{int(combo)}.json").read_bytes())
        key = budget+("_combo" if combo else "_base")
        path = Path(f"bench/m5_stream_cuda_{prefix}{key}.json")
        if not path.exists():
            row = launch(owner,arm,small,second=True,keep=True,onepass=True,weighted=combo)
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            time.sleep(5)
        row = json.loads(path.read_bytes())
        if row["arm"]!=arm or row["binary"]!=hashlib.sha256((LAB/f"m5_resident_{arm}.exe").read_bytes()).hexdigest():
            raise ValueError("profile build drift")
        times = counters(row["log"])
        for x,y,t in zip(row["rows"],ref["rows"],times,strict=True):
            if (any(x[k]!=y[k] for k in ("task","generated","choices","output_sha256","misses","prompt_misses","decode_misses","windows","drafts"))
                    or t["side_misses"]>x["misses"]):
                raise ValueError(f"profile drift {key} {x['task']}")
        tokens = sum(r["generated"]-1 for r in row["rows"])
        sums = {k:sum(t[k] for t in times) for k in times[0] if k!="widths"}
        results[key] = dict(totals=sums,decode_tokens=tokens,
            exposed_ms_per_token=sums["exposed"]/tokens/1e6,
            overlap_fraction=sums["overlap"]/sums["fetch"])
        results[key]["breakdown"] = buckets(row,times,"costdoc")
        print(key,results[key]["exposed_ms_per_token"],flush=True)
    return results


if __name__=="__main__":
    report = run(sys.argv[1])
    with Path("bench/m5_stream_cuda_costbins.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
