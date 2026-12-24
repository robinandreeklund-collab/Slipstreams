"""Compare complete multilingual suites with the reserve controls at fixed bytes."""
import json
from pathlib import Path

from check_m5_restore import audit
from report_m5_paired import pooled_pct


def load(name):
    return json.loads(Path(__file__).with_name(f"m5_stream_{name}.json").read_bytes())


def compare(suite,tag="moments",controls=None):
    fixed = load("reserve_plan")["policies"]["sensitivity"]["payload_bytes"]
    old = load("paired_summary")[suite]["cases"] if controls is None else controls
    rows = {}
    for lang,control in old.items():
        key = suite+"_"+lang
        ok = audit(key,tag)
        report = load(tag+"_"+key)
        if report["restoration"]["payload_bytes"] != fixed:
            raise ValueError("unequal byte counts")
        for mode,source in (("reserve","sensitivity"),(tag,tag)):
            m = report["results"][source]
            labels = report["labels"][source]
            if mode=="reserve" and (labels["all"]!=control["prompt"] or m["all"]["kl"]!=control["kl"]):
                raise ValueError("frozen summary mismatch")
            rows.setdefault(mode,{})[lang] = dict(prompt=labels["all"],body=labels["body"],
                kl=m["all"]["kl"],positions=m["all"]["n"],changes=m["all"]["changes"],
                passed=control["passed"] if mode=="reserve" else ok)
    result = {}
    for mode,cases in rows.items():
        n = sum(c["positions"] for c in cases.values())
        result[mode] = dict(positions=n,failed=[k for k,c in cases.items() if not c["passed"]],
            changes=sum(c["changes"] for c in cases.values()),
            mean_kl=sum(c["positions"]*c["kl"] for c in cases.values())/n,
            prompt_pct=pooled_pct([c["prompt"] for c in cases.values()]),
            body_pct=pooled_pct([c["body"] for c in cases.values()]))
    result["kl_improvements"] = sum(rows[tag][k]["kl"]<rows["reserve"][k]["kl"] for k in old)
    return result


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag",choices=["moments","sweep"],default="moments")
    tag = parser.parse_args().tag
    reports = {suite:compare(suite,tag) for suite in ("fare","dispatch")}
    print(reports)
    with Path(__file__).with_name(f"m5_stream_{tag}_summary.json").open("x") as f:
        json.dump(reports,f,indent=2,allow_nan=False)
        f.write("\n")
