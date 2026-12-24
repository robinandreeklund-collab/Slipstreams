"""Freeze an equal-weight blend of independent protection plans."""
import argparse
import copy
import json
import math
from pathlib import Path


def blend(a, b):
    selected = a["selected"]
    if len(set(selected)) != 32 or selected != b["selected"]:
        raise ValueError("unmatched experts")
    if a["calibration_ids_sha256"] == b["calibration_ids_sha256"]:
        raise ValueError("duplicate calibration")
    result = copy.deepcopy(a)
    result["additional_calibration_sha256"] = [b["calibration_ids_sha256"]]
    result["policy_method"] = "equal corpus weight, scores normalized by corpus sum"
    totals = []
    for plan in (a,b):
        if set(plan["records"]) != set(map(str,selected)):
            raise ValueError("expert coverage")
        scores = [row["score"] for row in plan["records"].values()]
        if any(not math.isfinite(s) or s < 0 for s in scores) or sum(scores) <= 0:
            raise ValueError("invalid calibration scores")
        totals.append(math.fsum(scores))
    for k,row in result["records"].items():
        other = b["records"][k]
        if any(row[t] != other[t] for t in ("frequency","bytes","sha256")):
            raise ValueError("codec or selection drift")
        row["score"] = (row["score"]/totals[0]+other["score"]/totals[1])/2
        row["hits"] += other["hits"]
    keep = sorted(selected,key=lambda e:-result["records"][str(e)]["score"])[:8]
    size = sum(3203072 if e in keep else result["records"][str(e)]["bytes"] for e in selected)
    result["policies"]["sensitivity"] = dict(keep=keep, payload_bytes=size, saving=1-size/(32*3203072))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("first", "second", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    plan = blend(json.loads(args.first.read_bytes()), json.loads(args.second.read_bytes()))
    with args.output.open("x") as f:
        json.dump(plan, f, indent=2, allow_nan=False)
        f.write("\n")
    print(plan["policies"]["sensitivity"])
