"""Audit saved development results against identical inputs and expert routing."""
import statistics
import sys
from report_m5_cuda_panel import KEYS,load,audit

def report(series):
    c=load("cuda_"+series)
    if not c["passed"] or c["rank_bytes"]!=380*3332 or len(set(c["order"]))!=380:
        raise ValueError("calibration gate")
    rows=[]
    for key in KEYS:
        r=load(f"cuda_{series}panel_{key}")
        old=load("cuda_momentpanel_"+key)
        for row in (r,old):
            audit(key,row,c["manifest_sha256"],set(c["order"]))
        if (c["rank_sha256"]!=r["rank_sha256"] or any(r[k]!=old[k] for k in
                ("reference_nll","device","active","route_counts","input_sha256"))):
            raise ValueError("unmatched control")
        rows.append(r)
    print(series,len(rows),sum(r["passed"] for r in rows),statistics.mean(r["kl"] for r in rows),
          max(r["ppl_pct"] for r in rows),sum(r["first_equal"] for r in rows))
    print("failed",[r["task"] for r in rows if not r["passed"]])

if __name__=="__main__":
    report(sys.argv[1] if len(sys.argv)>1 else "rankone")
