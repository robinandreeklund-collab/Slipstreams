"""Audit top-10 oracle intervention on the same fixtures, preserving incomplete coverage."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from report_m5_cuda_panel import KEYS,load
from report_m5_cuda_gainpanel import stats
from report_m5_cuda_pairpanel import report as paired


def report():
    pair = paired()
    if pair["pending"]:
        raise ValueError("incomplete two-layer controls")
    groups = {name:{} for name in ("only65","both")}
    done = {}
    for key in KEYS:
        path = Path(f"bench/m5_stream_cuda_oracle_{key}.json")
        if not path.exists():
            continue
        row = done[key] = json.loads(path.read_bytes())
        old = load("cuda_pairpanel_"+key)
        if (row["pair_sha256"]!=hashlib.sha256(json.dumps(old,sort_keys=True).encode()).hexdigest()
                or any(row[k]!=old[k] for k in ("input_sha256","task","device","positions","switched"))):
            raise ValueError("unmatched control: "+key)
        for name,group in groups.items():
            entry = row["results"][name]
            if entry["natural"]!=old["results"][name]:
                raise ValueError("unpaired natural branch: "+key)
            s = entry["fixed"]
            n = row["positions"]
            delta = 100*math.expm1(s["mixed_nll"]-s["reference_nll"])
            if (s["reference_nll"]!=entry["natural"]["reference_nll"] or not 0<=s["kl"]<math.inf
                    or not math.isclose(s["switched_kl_sum"]+s["stable_kl_sum"],n*s["kl"],abs_tol=1e-10)
                    or min(s["switched_kl_sum"],s["stable_kl_sum"]) < -1e-10
                    or not math.isclose(delta,s["ppl_pct"],abs_tol=1e-10)
                    or s["passed"] is not (s["first_equal"] and s["kl"]<=.01 and s["ppl_pct"]<=.5)):
                raise ValueError("invalid oracle metrics: "+key)
            group[key] = entry
    total = sum(v["positions"] for v in done.values())
    switched = sum(v["switched"] for v in done.values())
    results = {}
    for name,group in groups.items():
        modes = results[name] = {}
        if not total:
            continue
        for mode in ("natural","fixed"):
            scores = {k:dict(v[mode],positions=done[k]["positions"]) for k,v in group.items()}
            out = modes[mode] = stats(scores)
            for tag,count in (("switched",switched),("stable",total-switched)):
                out[tag+"_mean_kl"] = math.fsum(s[tag+"_kl_sum"] for s in scores.values())/count if count else None
        modes["kl_reduction_pct"] = 100*(1-modes["fixed"]["mean_kl"]/modes["natural"]["mean_kl"])
        modes["kl_improved_cases"] = sum(v["fixed"]["kl"]<v["natural"]["kl"] for v in group.values())
        if len(done)==len(KEYS) and modes["natural"]!=pair["results"][name]:
            raise ValueError("aggregate drift")
    return dict(completed=len(done),pending=[k for k in KEYS if k not in done],
                positions=total,switched=switched,results=results)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save",action="store_true")
    args = parser.parse_args()
    result = report()
    print(json.dumps(result,indent=2))
    if args.save:
        if result["pending"]:
            parser.error("incomplete")
        with Path("bench/m5_stream_cuda_route_summary.json").open("x") as f:
            json.dump(result,f,indent=2,allow_nan=False)
            f.write("\n")
