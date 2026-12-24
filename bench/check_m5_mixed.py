"""Audit mixed-block calibration coverage, exact byte budget and decision."""
import json
import math
import re
from pathlib import Path


def load(name):
    return json.loads(Path(__file__).with_name(f"m5_stream_{name}.json").read_bytes())


def audit(mixed,control,plan):
    policy = plan["policies"]["sensitivity"]
    active = set(map(str,set(plan["selected"])-set(policy["keep"])))
    if len(active)!=24 or set(mixed["records"])!=active or set(control["records"])!=active:
        raise ValueError("coverage")
    if (len(plan["selected"])!=32 or len(set(policy["keep"]))!=8 or
            control["payload"]["sweep"]!=policy["payload_bytes"]):
        raise ValueError("selection or budget drift")
    size = 8*3203072
    digests = set()
    w1 = 0
    for key in active:
        row = mixed["records"][key]["mixed"]
        old = control["records"][key]["sweep"]
        if (not re.fullmatch("[0-9a-f]{64}",row["sha256"]) or row["sha256"] in digests):
            raise ValueError("invalid or duplicate payload digest")
        digests.add(row["sha256"])
        if any(type(row[k]) is not int for k in ("bytes","changed","restored_w1","restored_w2")):
            raise ValueError("invalid counter")
        if row["baseline"]!=old["candidate"] or row["changed"]!=old["changed"]:
            raise ValueError("frozen error or selector drift")
        if row["bytes"]!=old["bytes"]+41216 or row["sha256"]==old["sha256"]:
            raise ValueError("record drift")
        if (row["restored_w1"]+row["restored_w2"]!=11776
                or min(row["restored_w1"],row["restored_w2"])<0):
            raise ValueError("block allocation")
        if len(row["candidate"])!=2:
            raise ValueError("trace coverage")
        for a,b in zip(row["baseline"],row["candidate"],strict=True):
            if (a is None)!=(b is None) or (b is not None and (not math.isfinite(b) or b<0)):
                raise ValueError("route coverage or error")
        size += row["bytes"]
        w1 += row["restored_w1"]
    if mixed["payload"]!={"mixed":size} or size!=87100943:
        raise ValueError("payload")
    changes = {}
    for key in ("calibration","calchat"):
        row = mixed["errors"][key]
        if (row["baseline"]!=control["errors"][key]["candidate"]
                or not math.isfinite(row["candidate"]) or row["candidate"]<0):
            raise ValueError("combined routed error")
        changes[key] = row["candidate"]/row["baseline"]-1
    passed = all(r["candidate"]<r["baseline"] for r in (mixed["errors"][k] for k in changes))
    if mixed["improved_both"] is not passed:
        raise ValueError("decision")
    return dict(bytes=size,restored_w1=w1,restored_w2=24*11776-w1,relative_changes=changes,passed=passed)


if __name__=="__main__":
    print(audit(load("mixed_calibration"),load("sweep_calibration"),load("reserve_plan")))
