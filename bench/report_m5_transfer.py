"""Audit the new cross-task panel against frozen controls and real routes."""
import json
from pathlib import Path

from report_m5_moments import compare, load
from report_m5_paired import summary


def report():
    plan = load("reserve_plan")
    baseline = summary("transfer",plan)
    paired = compare("transfer","sweep",baseline["cases"])
    for lang,row in baseline["cases"].items():
        data = load("sweep_transfer_"+lang)
        mask = data["results"]["sweep"]
        row["sweep"] = dict(kl=mask["all"]["kl"],first_equal=not mask["generation"]["changes"],
                            ppl_pct=data["labels"]["sweep"]["all"]["ppl_pct"],
                            passed=lang not in paired["sweep"]["failed"])
    return dict(paired=paired,coverage=baseline)


if __name__=="__main__":
    result = report()
    print(result["paired"])
    with Path(__file__).with_name("m5_stream_transfer_summary.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
