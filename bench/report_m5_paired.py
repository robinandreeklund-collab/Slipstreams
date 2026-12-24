"""Compare prompt-only tests across tasks without pooling away case failures."""
import argparse
import contextlib
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np

from check_m5_protection import audit

FOLDER = Path(__file__).resolve().parent
LAB = FOLDER.parent/".stream-lab"


def pooled_pct(rows):
    n = sum(row["n"] for row in rows)
    if n <= 0 or any(type(row["n"]) is not int or row["n"] <= 0 or not math.isfinite(row["delta_nll"]) for row in rows):
        raise ValueError("invalid label coverage")
    return 100*math.expm1(math.fsum(row["n"]*row["delta_nll"] for row in rows)/n)


def validate_routes(routes, positions):
    if (positions <= 0 or routes.shape != (positions,10) or routes.dtype.kind not in "iu"
            or routes.min()<0 or routes.max()>=512):
        raise ValueError("invalid top-10 expert routes")
    if np.any(np.diff(np.sort(routes,axis=1),axis=1)==0):
        raise ValueError("duplicate expert within a token")
    return routes.astype(np.int64,copy=False)


def calibration_counts(plan):
    counts = np.zeros(512,dtype=np.int64)
    hashes = [plan["calibration_ids_sha256"], *plan["additional_calibration_sha256"]]
    for key,digest in zip(("calibration","calchat"),hashes,strict=True):
        folder = LAB/key
        tokens = np.array(list(map(int,(folder/"ids.txt").read_text().split(","))),dtype="<i8")
        if hashlib.sha256(tokens.tobytes()).hexdigest() != digest:
            raise ValueError("calibration identity")
        routes = np.load(folder/"sub67_moe_topk_ids.npy")
        routes = validate_routes(routes,len(tokens))
        counts += np.bincount(routes.ravel(),minlength=len(counts))
    if any(counts[int(e)] != r["hits"] for e,r in plan["records"].items()):
        raise ValueError("calibration hit count drift")
    return counts


def summary(suite,plan):
    policy = plan["policies"]["sensitivity"]
    compressed = set(plan["selected"])-set(policy["keep"])
    counts = calibration_counts(plan)
    cases = {}
    seen = set()
    for lang in "en sv de fr es zh ja ar".split():
        key = suite+"_"+lang
        with contextlib.redirect_stdout(io.StringIO()):
            audit(key,FOLDER,LAB,None,plan,"reserve")
        r = json.loads((FOLDER/f"m5_stream_reserve_{key}.json").read_bytes())
        metrics = r["results"]["sensitivity"]
        labels = r["labels"]["sensitivity"]
        folder = LAB/r["control"]["fixture"]
        routes = np.load(folder/"sub67_moe_topk_ids.npy")
        routes = validate_routes(routes,r["control"]["positions"])
        # First body label is predicted by the last header position.
        start = len(plan["header"]["tokens"])-1
        body_routes = routes[start:start+labels["body"]["n"]]
        if len(body_routes) != labels["body"]["n"] or start+len(body_routes)!=len(routes)-2:
            raise ValueError("body alignment")
        calls = np.isin(body_routes,list(compressed))
        hits = counts[body_routes[calls]]
        active = set(body_routes[calls].tolist())
        seen.update(active)
        nll = metrics["prompt_next"]
        delta = math.expm1(nll["nll_b"]-nll["nll_a"])
        if not math.isclose(100*delta,labels["all"]["ppl_pct"],abs_tol=1e-9):
            raise ValueError("PPL disagreement")
        kl = metrics["all"]["kl"]
        first = metrics["generation"]["changes"]==0
        passed = (metrics.get("sensitivity_touch",{}).get("n",0)>0 and first and
                  kl <= .01 and delta <= .005 and policy["saving"] >= .15)
        cases[lang] = dict(prompt=labels["all"],body=labels["body"],kl=kl,
                           first_equal=first,passed=passed,body_experts=len(active),
                           unseen_calls=int((hits==0).sum()),
                           min_calibration_hits=int(hits.min()) if hits.size else None,
                           median_calibration_hits=float(np.median(hits)) if hits.size else None,
                           body_exposed_positions=int(calls.any(1).sum()),body_calls=int(calls.sum()))
    return dict(cases=cases, failed=[k for k,v in cases.items() if not v["passed"]],
                distinct_body_experts=len(seen),
                unobserved_in_calibration=sorted(e for e in compressed if not counts[e]),
                unseen_body_calls=sum(r["unseen_calls"] for r in cases.values()),
                pooled_prompt_pct=pooled_pct([v["prompt"] for v in cases.values()]),
                pooled_body_pct=pooled_pct([v["body"] for v in cases.values()]))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fare-only",action="store_true")
    args = p.parse_args()
    plan = json.loads((FOLDER/"m5_stream_reserve_plan.json").read_bytes())
    reports = {}
    for suite in (["fare"] if args.fare_only else ["fare","dispatch"]):
        report = reports[suite] = summary(suite,plan)
        print(suite,{k:v for k,v in report.items() if k!="cases"})
    if not args.fare_only:
        with (FOLDER/"m5_stream_paired_summary.json").open("x") as f:
            json.dump(reports,f,indent=2,allow_nan=False)
            f.write("\n")
