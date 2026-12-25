"""Audit exact-output cache sweep and compare against a same-capacity, fully dynamic control."""
import json
import statistics
from pathlib import Path
from check_m5_mixed import load


def audit(row):
    slots = ("0","10","24","48","80","112","144")
    if row["bytes"]!=144*3342336 or row["calls"]!=10*row["positions"] or row["drift"]["weighted"]>=1e-6:
        raise ValueError("budget or numerics")
    if set(row["policies"])!=set(slots):
        raise ValueError("missing split")
    times = row["median_us"]
    for k in slots:
        pol = row["policies"][k]
        values = row["samples_us"][k]
        if (pol["fixed"]+(int(k) or 10)!=144 or not 0<pol["misses"]<=row["calls"]
                or not 0<=pol["weighted_relative_l2"]<1e-6 or len(values)!=12
                or min(values)<=0 or statistics.median(values)!=times[k]):
            raise ValueError("invalid results")
    if row["policies"]["10"]["misses"]+row["policies"]["10"]["hits"]!=row["policies"]["0"]["misses"]:
        raise ValueError("exposure drift")
    return dict(layer=row["layer"],positions=row["positions"],best_dynamic_slots=int(min(slots,key=times.get)),
                dynamic_us=times["144"],split_us=times["48"],no_reuse_us=times["0"],
                vs_dynamic_pct=100*(1-times["48"]/times["144"]),
                vs_no_reuse_pct=100*(1-times["48"]/times["0"]),
                dynamic_misses=row["policies"]["144"]["misses"],split_misses=row["policies"]["48"]["misses"])


def report():
    rows = [load("cuda_split65"),*load("cuda_splitrepeat")]
    if [(r["layer"],r["positions"]) for r in rows]!=[(65,842),(67,842),(65,843),(67,843)]:
        raise ValueError("invalid trace order")
    return [audit(row) for row in rows]


if __name__=="__main__":
    result = report()
    print(json.dumps(result,indent=2))
    with Path("bench/m5_stream_cuda_split_summary.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
