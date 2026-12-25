"""Audit recorded GPU panels, never infer missing measurements."""
import json
from pathlib import Path
import sys
from report_m5_cuda_panel import KEYS
from check_m5_mixed import load


def audit(tag):
    rows = [load("cuda_"+tag+"_"+k) for k in KEYS]
    if len(set((row["table65"],row["table67"]) for row in rows))!=1:
        raise ValueError("lookup drift")
    for key,row in zip(KEYS,rows,strict=True):
        ref = load("cuda_panel_"+key)
        if any(row[k]!=ref[k] for k in ("input_sha256","device","positions","task")):
            raise ValueError("reference mismatch "+key)
        for v in row["results"].values():
            if v["reference_nll"]!=ref["reference_nll"] or v["passed"]!=(
                    v["first_equal"] and v["kl"]<=.01 and v["ppl_pct"]<=.5):
                raise ValueError("gate mismatch")
    summary = dict(cases=len(rows),positions=sum(r["positions"] for r in rows),
                   switched=sum(r["switched"] for r in rows))
    for k in ("only65","only67","both"):
        vals = [r["results"][k] for r in rows]
        summary[k] = dict(passed=sum(v["passed"] for v in vals),
                          changed_first=sum(not v["first_equal"] for v in vals),
                          mean_case_kl=sum(v["kl"] for v in vals)/len(vals),
                          worst_ppl_pct=max(v["ppl_pct"] for v in vals),
                          failures=[key for key,v in zip(KEYS,vals) if not v["passed"]])
    return summary


if __name__=="__main__":
    tag = sys.argv[1]
    if tag not in ("ratepanel","ratehot","rateimpact","ratetier","ratefloor","ratemid","ratechannel"):
        raise ValueError(tag)
    result = audit(tag)
    print(tag,result["both"])
    with Path("bench/m5_stream_cuda_summary_"+tag+".json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
