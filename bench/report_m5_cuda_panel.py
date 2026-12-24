"""Audit saved CUDA prefill scores and report incomplete cases separately."""
import hashlib
import json
import math
from pathlib import Path
import struct
from check_m5_mixed import load

KEYS = "sv ferry code tools queue_chat queue_plain routes".split()
for panel in ("breadth","transfer","fare","dispatch"):
    KEYS.extend(load(panel+"_ids"))


def audit(key,row,manifest,active):
    if row["task"]!=key or row["manifest_sha256"]!=manifest:
        raise ValueError("case or calibration drift")
    folder = Path(".stream-lab")/("hold_sv" if key=="fare_sv" else key)
    tokens = list(map(int,(folder/"ids.txt").read_text().split(",")))
    if hashlib.sha256(struct.pack(f"<{len(tokens)}q",*tokens)).hexdigest()!=row["input_sha256"]:
        raise ValueError("input drift")
    n = len(tokens)
    counts = row["route_counts"]
    if (row["positions"]!=n or len(counts)!=512 or sum(counts)!=10*n or
            any(type(x)!=int or not 0<=x<=n for x in counts) or
            sorted(i for i in active if counts[i])!=row["active"]):
        raise ValueError("invalid exposure")
    change = 100*math.expm1(row["mixed_nll"]-row["reference_nll"])
    if not math.isclose(change,row["ppl_pct"],abs_tol=1e-10) or not 0<=row["kl"]<math.inf:
        raise ValueError("invalid metrics")
    if row["passed"] is not bool(row["active"] and row["kl"]<=.01 and change<=.5 and row["first_equal"]):
        raise ValueError("invalid verdict")


if __name__=="__main__":
    data = load("mixed_calibration")
    digest = hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
    active = set(map(int,data["records"]))
    done = {}
    for key in KEYS:
        path = Path(f"bench/m5_stream_cuda_panel_{key}.json")
        if path.exists():
            row = json.loads(path.read_bytes())
            audit(key,row,digest,active)
            done[key] = row
    print("verified",len(done),"of",len(KEYS),"failures",[k for k,r in done.items() if not r["passed"]])
    for key,row in done.items():
        print(key,round(row["seconds"],2),round(row["ppl_pct"],4),row["first_equal"])
