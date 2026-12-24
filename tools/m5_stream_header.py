"""Protect fixed chat header routes, filling spare slots from the frozen blend."""
import hashlib
import json
from pathlib import Path

import numpy as np

prefix = [1,36,3745,69242,1322,7435,1719,1449,1557,1418,2358,23665,37,3]


def protect(plan, tokens, ids, width=10):
    digest = hashlib.sha256(tokens.astype("<i8").tobytes()).hexdigest()
    if [digest] != plan["additional_calibration_sha256"] or tokens[:len(prefix)].tolist() != prefix:
        raise ValueError("unexpected calibration")
    if width not in (10,11) or ids.shape != (len(tokens),width) or not np.issubdtype(ids.dtype, np.integer):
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
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reserve", action="store_true")
    args = parser.parse_args()
    folder = Path("bench")
    d = Path(".stream-lab/calchat")
    tokens = np.array(list(map(int,(d/"ids.txt").read_text().split(","))))
    ids = np.load(d/"sub67_moe_topk_ids.npy")
    tag = "header"
    if args.reserve:
        import m5_stream_suffix as t
        import torch
        torch.set_num_threads(2)
        r = Path.home()/".cache/inferensmotor/mistral5-nano-release"
        m = t.ref.Model(t.ref.Store(r),json.loads((r/"params.json").read_bytes()))
        t.prepare(m, d, tokens)
        x = m.read_norm(t.read(d,"sub65_moe_streams"),t.PRE+".shortcut_moe_reader.read_logit",
                        t.PRE+".shortcut_moe_pre_norm.weight")
        scores = (x @ m.vec(t.PRE+".gate.weight").T).sigmoid()+m.vec(t.PRE+".router_biases")
        ranked = torch.argsort(scores, descending=True, stable=True)[:, :11].numpy()
        if not np.array_equal(ranked[:,:10],ids):
            raise ValueError("calibration routing drift")
        ids = ranked
        tag = "reserve"
    plan = protect(json.loads((folder/"m5_stream_blend_plan.json").read_bytes()),
                   tokens, ids, 11 if args.reserve else 10)
    if args.reserve:
        plan["header"]["width"] = 11
        plan["policy_method"] = "protect header top ten plus first runner-up then fill by normalized blend"
    with (folder/f"m5_stream_{tag}_plan.json").open("x") as f:
        json.dump(plan, f, indent=2, allow_nan=False)
        f.write("\n")
    print(plan["policies"]["sensitivity"])
