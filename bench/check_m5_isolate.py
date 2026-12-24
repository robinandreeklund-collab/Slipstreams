"""Check the two-call interventions and split direct versus downstream loss."""
import json
import math
from pathlib import Path

import numpy as np


def load(name):
    return json.loads(Path(__file__).with_name(f"m5_stream_{name}.json").read_bytes())


def audit(key):
    case = load("isolate_"+key)
    baseline = load("sweep_"+key)
    ctl = baseline["control"]
    if (case["key"]!=key or case["input_sha256"]!=ctl["input_sha256"]
            or case["manifest_sha256"]!=baseline["restoration"]["manifest_sha256"]):
        raise ValueError("fixture identity")
    lab = Path(__file__).resolve().parents[1]/".stream-lab"
    routes = np.load(lab/key/"sub67_moe_topk_ids.npy")
    plan = load("reserve_plan")
    active = set(plan["selected"])-set(plan["policies"]["sensitivity"]["keep"])
    calls = [dict(position=int(i),rank=int(j)+1,expert=int(routes[i,j]))
             for i,j in np.argwhere(np.isin(routes,list(active)))]
    if calls!=case["calls"] or len(calls)!=2 or calls[0]["position"]==calls[1]["position"]:
        raise ValueError("exposure mismatch")
    rows = case["rows"]
    for name in ("sweep","sensitivity","first","second"):
        row = rows[name]
        loc = row["locality"]
        score = row["prompt"]
        if name in ("sweep","sensitivity") and score!=baseline["results"][name]["prompt_next"]:
            raise ValueError("paired control")
        positions = [c["position"] for c in calls]
        if name in ("first","second"):
            positions = [positions[int(name=="second")]]
        if (len(positions)!=loc["exposed"]["n"] or loc["unexposed"]["n"]+len(positions)!=len(routes)-1
                or loc["peak_exposed"]!=(loc["peak_position"] in positions)):
            raise ValueError("wrong predictor labels")
        if not math.isclose((len(routes)-1)*(score["nll_b"]-score["nll_a"]),row["net"],abs_tol=1e-10):
            raise ValueError("net loss")
    if not math.isclose(rows["sweep"]["net"],rows["first"]["net"]+rows["second"]["net"]+case["interaction"],abs_tol=1e-10):
        raise ValueError("interaction mismatch")
    print(key,"calls",calls,"NLL first, second, interaction, joint, joint downstream",
          *(round(rows[k]["net"],6) for k in ("first","second")),round(case["interaction"],6),
          round(rows["sweep"]["net"],6),round(rows["sweep"]["locality"]["unexposed"]["net"],6))


if __name__=="__main__":
    for key in ("transfer_zh","transfer_en","transfer_ja"):
        audit(key)
