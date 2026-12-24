"""Compare two audited candidates at different byte budgets, panel by panel."""
import json
from pathlib import Path

from check_m5_restore import audit
from report_m5_moments import load
from report_m5_paired import pooled_pct


def summarize(rows):
    if not rows:
        raise ValueError("empty panel")
    sizes = {r["bytes"] for r in rows.values()}
    if len(sizes)!=1:
        raise ValueError("inconsistent sample bytes")
    count = sum(r["all"]["n"] for r in rows.values())
    return dict(sample_bytes=sizes.pop(),positions=count,
                failed=[k for k,r in rows.items() if not r["passed"]],
                changed_next=[k for k,r in rows.items() if r["first_changed"]],
                mean_kl=sum(r["all"]["kl"]*r["all"]["n"] for r in rows.values())/count,
                prompt_ppl_pct=pooled_pct([r["prompt"] for r in rows.values()]),
                body_ppl_pct=pooled_pct([r["body"] for r in rows.values()]))


def compare(keys,variants=("sweep","mixed")):
    if len(set(keys))!=len(keys):
        raise ValueError("repeated fixture")
    a,b = variants
    rows = {a:{},b:{}}
    for key in keys:
        controls = []
        for tag in variants:
            ok = audit(key,tag)
            data = load(tag+"_"+key)
            metrics = data["results"][tag]
            labels = data["labels"][tag]
            controls.append((data["control"],metrics["prompt_next"]["nll_a"]))
            rows[tag][key] = dict(passed=ok,all=metrics["all"],prompt=labels["all"],
                                  body=labels["body"],bytes=data["restoration"]["payload_bytes"],
                                  first_changed=bool(metrics["generation"]["changes"]))
        if controls[0]!=controls[1]:
            raise ValueError("unpaired reference")
    out = {k:summarize(v) for k,v in rows.items()}
    out["regressions"] = [k for k in keys if rows[a][k]["passed"] and not rows[b][k]["passed"]]
    out["recoveries"] = [k for k in keys if not rows[a][k]["passed"] and rows[b][k]["passed"]]
    return out


if __name__=="__main__":
    panels = {name:list(load(name+"_ids")) for name in ("fare","dispatch","transfer","breadth")}
    panels["development"] = "sv ferry code tools queue_chat queue_plain routes".split()
    results = {name:compare(keys) for name,keys in panels.items()}
    with Path(__file__).with_name("m5_stream_mixed_summary.json").open("x") as f:
        json.dump(results,f,indent=2,allow_nan=False)
        f.write("\n")
