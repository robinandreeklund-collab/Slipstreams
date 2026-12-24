"""Compare prompt-only tests across tasks without pooling away case failures."""
import argparse
import contextlib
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
    if n <= 0 or any(row["n"] <= 0 or not math.isfinite(row["delta_nll"]) for row in rows):
        raise ValueError("invalid label coverage")
    return 100*math.expm1(math.fsum(row["n"]*row["delta_nll"] for row in rows)/n)


def summary(suite,plan):
    policy = plan["policies"]["sensitivity"]
    compressed = set(plan["selected"])-set(policy["keep"])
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
        # First body label is predicted by the last header position.
        start = len(plan["header"]["tokens"])-1
        body_routes = routes[start:start+labels["body"]["n"]]
        if len(body_routes) != labels["body"]["n"] or start+len(body_routes)!=len(routes)-2:
            raise ValueError("body alignment")
        calls = np.isin(body_routes,list(compressed))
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
                           body_exposed_positions=int(calls.any(1).sum()),body_calls=int(calls.sum()))
    return dict(cases=cases, failed=[k for k,v in cases.items() if not v["passed"]],
                distinct_body_experts=len(seen),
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
