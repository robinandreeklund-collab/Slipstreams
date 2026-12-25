"""Adaptive resident CLI. Match every token to deterministic controls."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_warmcli import LAB, launch


def run(owner,combined=False,fixed=False):
    reference = None
    base,candidate = ("docbase","doccombo") if combined else ("autobase","autolinear")
    if fixed:
        if not combined:
            raise ValueError("fixed comparison requires documents")
        base,candidate = "fixdocbase","fixdoccombo"
        reference = json.loads(Path("bench/m5_stream_cuda_doccombo16_0.json").read_bytes())["rows"]
        fixed_rows = None
    if not combined:
        reference = []
        for name in ("resident16","second16"):
            reference.extend(json.loads(Path(f"bench/m5_stream_cuda_{name}_0.json").read_bytes())["rows"][:8])
    results = {}
    for small in ((False,True) if fixed else (True,False)):
        tag = ("fixdoc" if fixed else "doccombo" if combined else "auto")+("16" if small else "full")
        runs = []
        for i,arm in enumerate((base,candidate,candidate,base)):
            path = Path(f"bench/m5_stream_cuda_{tag}_{i}.json")
            if not path.exists():
                enable = combined and arm==candidate
                row = launch(owner,arm,small,second=True,onepass=enable,keep=enable)
                with path.open("x") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                    f.write("\n")
                time.sleep(5)
            row = json.loads(path.read_bytes())
            if row["arm"]!=arm or row["binary"]!=hashlib.sha256((LAB/f"m5_resident_{arm}.exe").read_bytes()).hexdigest():
                raise ValueError("build drift")
            if reference is None:
                reference = row["rows"]
            for x,y in zip(row["rows"],reference,strict=True):
                if any(x[k]!=y[k] for k in ("task","generated","output_sha256")):
                    raise ValueError(f"greedy drift {path} {x['task']}")
            if fixed:
                if fixed_rows is None:
                    fixed_rows = row["rows"]
                for r,b in zip(row["rows"],fixed_rows,strict=True):
                    if (r["windows"]!=[0,r["drafts"],0] or r["paused"] or r["copies"] or
                            any(r[k]!=b[k] for k in ("choices","windows","drafts"))):
                        raise ValueError(f"window drift {path} {r['task']}")
            runs.append(row)
            print(tag,i,arm,row["peak_mib"],flush=True)
        for arm in (base,candidate):
            data = [r for q in runs if q["arm"]==arm for r in q["rows"]]
            decode = sum(r["decode"] for r in data)
            ttft = sum(r["ttft"] for r in data)
            emitted = sum(r["generated"] for r in data)
            results[f"{tag}_{arm}"] = dict(ttft_s=ttft/len(data),emitted=emitted,
                windows=list(map(sum,zip(*(r["windows"] for r in data)))),
                pauses=sum(r["paused"] for r in data),drafts=sum(r["drafts"] for r in data),
                misses=sum(r["misses"] for r in data),peak_mib=max(r["peak_mib"] for r in runs if r["arm"]==arm),
                decode_tps=(emitted-len(data))/decode,request_tps=emitted/(ttft+decode))
    return results


if __name__=="__main__":
    report = run(sys.argv[1])
    print(report)
    with Path("bench/m5_stream_cuda_autocli.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
