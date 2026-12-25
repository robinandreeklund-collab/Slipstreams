"""Compare default chunks vs one pass with the same credit policy."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_warmcli import LAB, launch


def run(owner,linear=False):
    a,b = ("exact","linear") if linear else ("credit","exact")
    result = {}
    for small in (True,False):
        budget = "exact16" if small else "exactfull"
        tag = budget.replace("exact","linear") if linear else budget
        runs = []
        for i,arm in enumerate((a,b,b,a)):
            path = Path(f"bench/m5_stream_cuda_{tag}_{i}.json")
            if not path.exists():
                row = launch(owner,arm,small)
                with path.open("x") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                    f.write("\n")
                print(tag,arm,i,row["peak_mib"],flush=True)
                time.sleep(5)
            row = json.loads(path.read_bytes())
            if row["arm"]!=arm or row["binary"]!=hashlib.sha256((LAB/f"m5_resident_{arm}.exe").read_bytes()).hexdigest():
                raise ValueError("resident build drift")
            prior = json.loads(Path(f"bench/m5_stream_cuda_{'resident16' if small else 'residentfull'}_1.json").read_bytes())
            if any(r[k]!=ref[k] for r,ref in zip(row["rows"],prior["rows"],strict=True)
                   for k in ("task","generated","choices","output_sha256")):
                raise ValueError("panel drift")
            if linear:
                prior = json.loads(Path(f"bench/m5_stream_cuda_{budget}_1.json").read_bytes())
                replay = json.loads(Path("bench/m5_stream_cuda_layercredit.json").read_bytes())
                loads = replay["cases"][row["rows"][0]["task"]][budget]["decode"]
                label = "linear_16" if small else "linear_32"
                expected = prior["rows"][0]["misses"]-loads[0]+loads[replay["labels"].index(label)]
                if arm==b and row["rows"][0]["misses"]!=expected:
                    raise ValueError(f"unmatched layer replay {path}")
            if arm==a and (row["binary"]!=prior["binary"] or
                    [r["misses"] for r in row["rows"]]!=[r["misses"] for r in prior["rows"]]):
                raise ValueError("control drift")
            runs.append(row)
        for arm in (a,b):
            for start in (0,8):
                rows = [r for q in runs if q["arm"]==arm for r in q["rows"][start:start+8]]
                decode = sum(r["decode"] for r in rows)
                ttft = sum(r["ttft"] for r in rows)
                emitted = sum(r["generated"] for r in rows)
                result[f"{tag}_{arm}_{start}"] = dict(mean_ttft_s=ttft/len(rows),
                    decode_tps=(emitted-len(rows))/decode,request_tps=emitted/(ttft+decode),
                    misses=sum(r["misses"] for r in rows))
    return result


if __name__=="__main__":
    mode = "linearcli" if sys.argv[2:]==["linear"] else "exactwidth"
    report = run(sys.argv[1],mode=="linearcli")
    print(report)
    with Path(f"bench/m5_stream_cuda_{mode}.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
