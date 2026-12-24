"""Audit gain byte cost, calibration controls, and local cache before replay."""
import hashlib
import json
import math
from pathlib import Path
import re
from check_m5_mixed import load


def width(row):
    if "layout" not in row:
        return 768
    if row["layout"]=="w2_column_groups8":
        return 512
    if row["layout"]=="w2_ternary64":
        return 884
    raise ValueError("unknown gain layout")


def audit(row, manifest):
    digest = hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    if row["manifest_sha256"]!=digest or digest!=load("cuda_direct")["manifest_sha256"]:
        raise ValueError("unpaired calibration")
    if row.get("fit")=="wide_routed":
        source = hashlib.sha256(json.dumps(load("cuda_calwide"),sort_keys=True).encode()).hexdigest()
        if row["trace_sha256"]!=source:
            raise ValueError("wide trace drift")
    order = sorted(map(int,manifest["records"]))
    if row["order"]!=order or len(order)!=24 or row["scale"]!=1024:
        raise ValueError("gain layout")
    size = manifest["payload"]["mixed"]+len(order)*width(row)
    if row["payload_bytes"]!=size or size>32*3203072*.85:
        raise ValueError("gain budget")
    if set(row["errors"])!={"calibration","calchat"}:
        raise ValueError("missing calibration trace")
    changes = {}
    for key,err in row["errors"].items():
        a,b = err["mixed"],err["gain"]
        if not (math.isfinite(a) and math.isfinite(b) and a>0 and b>=0):
            raise ValueError("invalid calibration error")
        changes[key] = b/a-1
    passed = all(e["gain"]<e["mixed"] for e in row["errors"].values())
    if row["passed"] is not passed or not re.fullmatch("[0-9a-f]{64}",row["gain_sha256"]):
        raise ValueError("invalid gain verdict")
    return changes


def read(row):
    blob = Path(".stream-lab",row["gain_sha256"]+".gain").read_bytes()
    if len(blob)!=24*width(row) or hashlib.sha256(blob).hexdigest()!=row["gain_sha256"]:
        raise ValueError("gain cache drift")
    return blob


if __name__=="__main__":
    import sys
    mode = {"wide":"widegain","joint":"jointgain","groups":"groupgain","ternary":"tritgain","rows":"gain"}[sys.argv[1] if len(sys.argv)>1 else "rows"]
    row = load("cuda_"+mode)
    if width(row) in (512,884):
        baseline = load("cuda_gain")["errors"]
        if any(row["errors"][k]["mixed"]!=v["mixed"] for k,v in baseline.items()):
            raise ValueError("baseline changed")
    print(audit(row,load("mixed_calibration")))
    if row["passed"]:
        read(row)
        if mode in ("tritgain","jointgain","widegain"):
            prior = load("cuda_groupgain")
            if not all(row["errors"][k]["gain"]<v["gain"] for k,v in prior["errors"].items()):
                print("does not improve both grouped controls")
                raise SystemExit(3)
    else:
        print("rejected, no replay")
        raise SystemExit(3)
