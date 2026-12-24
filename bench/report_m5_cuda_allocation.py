"""Compare calibration-only expert allocation policies at the same minimum savings."""
import argparse
import hashlib
import json
from pathlib import Path
from report_m5_cuda_gainpanel import stats
from report_m5_cuda_panel import KEYS,audit,load


def report(mode):
    base = load("cuda_momentpack")
    rank = load("cuda_momentprotect")
    plan = rank if mode=="rerank" else load("cuda_coldpack")
    keep = plan["keep"]
    active = set(range(512))-set(keep)
    narrow = set(plan.get("narrow",[]))
    order = sorted(range(512),key=lambda e:-rank["scores"][e])
    if (keep!=order[:len(keep)] or not rank["passed"] or not narrow<=active
            or len(narrow)!=(173 if mode=="cold" else 0)
            or plan["calibration_sha256"]!=base["calibration_sha256"]):
        raise ValueError("unmatched plan")
    records = {e:v for e,v in base["experts"].items() if int(e) in active}
    if narrow:
        if set(plan["records"])!=set(records) or plan["verified_values"]!=len(narrow)*2*4096*768:
            raise ValueError("record coverage")
        for e,row in plan["records"].items():
            if int(e) in narrow:
                if row["bytes"]!=records[e]["bytes"]-65792:
                    raise ValueError("compact bytes")
            elif row!=records[e]:
                raise ValueError("unexpected mixed record")
        records = plan["records"]
    size = len(keep)*3203072+sum(v["bytes"] for v in records.values())+(128 if narrow else 64)
    digest = hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest()
    if (digest!=plan["manifest_sha256" if narrow else "records_sha256"] or
            size!=plan["bytes"] or size>.85*base["row2_bytes"]):
        raise ValueError("budget or identity")
    rows = {}
    counts = [0]*512
    for key in KEYS:
        path = Path(f"bench/m5_stream_cuda_{mode}panel_{key}.json")
        if not path.exists():
            continue
        row = rows[key] = json.loads(path.read_bytes())
        audit(key,row,digest,active)
        original = load("cuda_panel_"+key)
        if not row["prefix_hit"] or any(row[k]!=original[k] for k in
                ("input_sha256","reference_nll","device","route_counts")):
            raise ValueError("unmatched control")
        counts = [a+b for a,b in zip(counts,row["route_counts"],strict=True)]
    return dict(completed=len(rows),pending=[k for k in KEYS if k not in rows],
                keep=len(keep),mixed_calls=sum(counts[e] for e in active-narrow),
                narrow_calls=sum(counts[e] for e in narrow),bytes=size,
                saved_pct=100*(1-size/base["row2_bytes"]),overall=stats(rows))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("rerank","cold"))
    parser.add_argument("--save",action="store_true")
    args = parser.parse_args()
    result = report(args.mode)
    print(json.dumps(result,indent=2))
    if args.save:
        if result["pending"]:
            parser.error("incomplete")
        with Path(f"bench/m5_stream_cuda_{args.mode}_summary.json").open("x") as f:
            json.dump(result,f,indent=2,allow_nan=False)
            f.write("\n")
