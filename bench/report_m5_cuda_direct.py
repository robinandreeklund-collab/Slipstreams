"""Pool real expert errors before routing, preserving paired per-fixture regressions."""
import json
import math
from check_m5_mixed import load


def aggregate(cases, metric):
    rows = [r["comparisons"][metric] for r in cases.values()]
    for row in rows:
        if any(not math.isfinite(row[k]) or row[k]<0 for k in ("sse","energy","max_abs")):
            raise ValueError("invalid error")
        if type(row["changed"]) is not int or row["changed"]<0:
            raise ValueError("invalid count")
    return dict(relative_l2=math.sqrt(math.fsum(r["sse"] for r in rows)/
                                      math.fsum(r["energy"] for r in rows)),
                changed=sum(r["changed"] for r in rows),max_abs=max(r["max_abs"] for r in rows))


def compare(prior, current):
    if set(current)!=set(prior) or not current:
        raise ValueError("unpaired panel")
    worse = []
    for key,case in current.items():
        old = prior[key]["comparisons"]["cpu_codec"]
        new = case["comparisons"]
        if case["calls"]!=prior[key]["calls"] or any(
                new[m]["energy"]!=old["energy"] for m in ("cpu_codec","direct_codec")):
            raise ValueError("unpaired baseline")
        if new["direct_codec"]["sse"]>old["sse"]:
            worse.append(key)
    metrics = ("w1","w2","hidden","w2_direct_input","activation_effect","chained","cpu_codec","direct_codec")
    return dict(calls=sum(c["calls"] for c in current.values()),sweep=aggregate(prior,"cpu_codec"),
                mixed={m:aggregate(current,m) for m in metrics},higher_error=worse)


if __name__=="__main__":
    result = compare(load("cuda_sweep")["cases"],load("cuda_direct")["cases"])
    print(json.dumps(result,indent=2,allow_nan=False))
