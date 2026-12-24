"""Protect fixed chat header routes, filling spare slots from the frozen blend."""
import hashlib
import json
from pathlib import Path

import numpy as np

prefix = [1,36,3745,69242,1322,7435,1719,1449,1557,1418,2358,23665,37,3]


def protect(plan, tokens, ids):
    digest = hashlib.sha256(tokens.astype("<i8").tobytes()).hexdigest()
    if [digest] != plan["additional_calibration_sha256"] or tokens[:len(prefix)].tolist() != prefix:
        raise ValueError("unexpected calibration")
    if ids.shape != (len(tokens),10) or not np.issubdtype(ids.dtype, np.integer):
        raise ValueError("route shape or dtype")
    selected = plan["selected"]
    routes = ids[:len(prefix)-1]
    mandatory = sorted(set(selected).intersection(routes.ravel().tolist()))
    if not 0 < len(mandatory) <= 8:
        raise ValueError("infeasible coverage")
    rest = sorted((e for e in selected if e not in mandatory),
                  key=lambda e: -plan["records"][str(e)]["score"])
    keep = mandatory + rest[:8-len(mandatory)]
    size = sum(3203072 if e in keep else plan["records"][str(e)]["bytes"] for e in selected)
    plan["header"] = dict(tokens=prefix, mandatory=mandatory,
                          routes_sha256=hashlib.sha256(routes.astype("<i8").tobytes()).hexdigest())
    plan["policy_method"] = "protect header prediction routes then fill by normalized blend"
    plan["policies"]["sensitivity"] = dict(keep=keep, payload_bytes=size, saving=1-size/(32*3203072))
    return plan


if __name__ == "__main__":
    folder = Path("bench")
    d = Path(".stream-lab/calchat")
    plan = protect(json.loads((folder/"m5_stream_blend_plan.json").read_bytes()),
                   np.array(list(map(int,(d/"ids.txt").read_text().split(",")))),
                   np.load(d/"sub67_moe_topk_ids.npy"))
    with (folder/"m5_stream_header_plan.json").open("x") as f:
        json.dump(plan, f, indent=2, allow_nan=False)
        f.write("\n")
    print(plan["policies"]["sensitivity"])
