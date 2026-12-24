"""Audit the new cross-task panel against frozen controls and real routes."""
import argparse
import json
import numpy as np
from pathlib import Path

from report_m5_moments import compare, load
from report_m5_paired import summary, validate_routes


def report(suite="transfer"):
    plan = load("reserve_plan")
    baseline = summary(suite,plan)
    paired = compare(suite,"sweep",baseline["cases"])
    for lang,row in baseline["cases"].items():
        data = load(f"sweep_{suite}_"+lang)
        mask = data["results"]["sweep"]
        row["sweep"] = dict(kl=mask["all"]["kl"],first_equal=not mask["generation"]["changes"],
                            ppl_pct=data["labels"]["sweep"]["all"]["ppl_pct"],
                            passed=lang not in paired["sweep"]["failed"])
    result = dict(paired=paired,coverage=baseline)
    if suite=="breadth":
        result["route_delta"] = route_delta(plan,suite)
    return result


def route_delta(plan,suite):
    prior = load("sweep_coverage")
    active = sorted(set(plan["selected"])-set(plan["policies"]["sensitivity"]["keep"]))
    counts = np.zeros(512,dtype=np.int64)
    for key in load(suite+"_ids"):
        folder = Path(__file__).resolve().parents[1]/".stream-lab"/key
        routes = np.load(folder/"sub67_moe_topk_ids.npy")
        routes = validate_routes(routes,load("sweep_"+key)["control"]["positions"])
        counts += np.bincount(routes.ravel(),minlength=512)
    previous = prior["fresh"]
    if set(previous["by_expert"])!=set(map(str,active)):
        raise ValueError("coverage population changed")
    return dict(calls=int(counts[active].sum()),by_expert={str(e):int(counts[e]) for e in active},
                added=[e for e in previous["missed"] if counts[e]],
                still_absent=[e for e in previous["missed"] if not counts[e]])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite",choices=["transfer","breadth"],default="transfer")
    suite = parser.parse_args().suite
    result = report(suite)
    print(result["paired"])
    with Path(__file__).with_name(f"m5_stream_{suite}_summary.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
