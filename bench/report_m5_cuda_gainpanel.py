"""Compare GPU gains against Mixed on exactly the same completed cases."""
import argparse
import json
import math
from pathlib import Path
from check_m5_mixed import load
from report_m5_cuda_gain import audit as check_gain
from report_m5_cuda_panel import KEYS, audit


def stats(rows):
    n = sum(r["positions"] for r in rows.values())
    if not n:
        return None
    delta = math.fsum((r["positions"]-1)*(r["mixed_nll"]-r["reference_nll"]) for r in rows.values())
    return dict(positions=n,mean_kl=math.fsum(r["positions"]*r["kl"] for r in rows.values())/n,
                pooled_ppl_pct=100*math.expm1(delta/(n-len(rows))),
                failed=[k for k,r in rows.items() if not r["passed"]],
                next_changed=[k for k,r in rows.items() if not r["first_equal"]],
                worst_ppl_pct=max(r["ppl_pct"] for r in rows.values()))


def report(mode):
    manifest = load("mixed_calibration")
    gain = load("cuda_"+mode)
    check_gain(gain,manifest)
    if not gain["passed"]:
        raise ValueError("rejected candidate")
    old,new = {},{}
    for key in KEYS:
        path = Path(f"bench/m5_stream_cuda_{mode}panel_{key}.json")
        if not path.exists():
            continue
        a = old[key] = load("cuda_panel_"+key)
        b = new[key] = json.loads(path.read_bytes())
        for row in (a,b):
            audit(key,row,gain["manifest_sha256"],set(gain["order"]))
        if any(a[k]!=b[k] for k in ("input_sha256","reference_nll","device","active","route_counts")):
            raise ValueError("unpaired case "+key)
        if b["gain_sha256"]!=gain["gain_sha256"]:
            raise ValueError("gain drift")
    return dict(completed=len(new),pending=[k for k in KEYS if k not in new],
                mixed=stats(old),candidate=stats(new),payload_bytes=gain["payload_bytes"],
                recoveries=[k for k in new if not old[k]["passed"] and new[k]["passed"]],
                regressions=[k for k in new if old[k]["passed"] and not new[k]["passed"]])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",default="groupgain",choices=["gain","groupgain","tritgain","jointgain","widegain"])
    parser.add_argument("--save",action="store_true")
    args = parser.parse_args()
    result = report(args.mode)
    print(json.dumps(result,indent=2))
    if args.save:
        if result["pending"]:
            parser.error("incomplete panel")
        with Path(f"bench/m5_stream_cuda_{args.mode}_summary.json").open("x") as f:
            json.dump(result,f,indent=2,allow_nan=False)
            f.write("\n")
