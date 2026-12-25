"""Original engine vs one-pass and causal credit on separate prompts."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_warmcli import LAB, launch


def run(owner,wide=False):
    prefix = 'wide' if wide else 'second'
    results = {}
    control = None
    for small in (True,False):
        tag = prefix+("16" if small else "full")
        runs = []
        for i,arm in enumerate((prefix+"base",prefix+"linear",prefix+"linear",prefix+"base")):
            path = Path(f"bench/m5_stream_cuda_{tag}_{i}.json")
            if not path.exists():
                row = launch(owner,arm,small,second=True)
                with path.open("x") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                    f.write("\n")
                time.sleep(5)
            row = json.loads(path.read_bytes())
            if row["arm"]!=arm or row["binary"]!=hashlib.sha256((LAB/f"m5_resident_{arm}.exe").read_bytes()).hexdigest():
                raise ValueError("second panel build drift")
            if control is None:
                control = row["rows"][:8]
            if any(x[k]!=y[k] for x,y in zip(row["rows"],control*2,strict=True)
                   for k in ("task","generated","choices","output_sha256")):
                raise ValueError(f"output drift {path}")
            runs.append(row)
            print(tag,i,arm,row["peak_mib"],flush=True)
        for arm in (prefix+"base",prefix+"linear"):
            data = [r for q in runs if q["arm"]==arm for r in q["rows"]]
            decode = sum(r["decode"] for r in data)
            ttft = sum(r["ttft"] for r in data)
            emitted = sum(r["generated"] for r in data)
            results[f"{tag}_{arm}"] = dict(ttft_s=ttft/len(data),emitted=emitted,
                misses=sum(r["misses"] for r in data),peak_mib=max(r["peak_mib"] for r in runs if r["arm"]==arm),
                decode_tps=(emitted-len(data))/decode,request_tps=emitted/(ttft+decode))
    return results


if __name__=="__main__":
    mode = "widecli" if sys.argv[2:]==["wide"] else "secondcli"
    report = run(sys.argv[1],mode=="widecli")
    print(report)
    with Path(f"bench/m5_stream_cuda_{mode}.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
