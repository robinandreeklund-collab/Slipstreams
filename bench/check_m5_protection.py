"""Audit protected-expert replay reports, including route coverage from local dumps."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


def check_routes(ids, positions):
    if (ids.shape != (positions,10) or not np.issubdtype(ids.dtype,np.integer)
            or np.any(ids<0) or np.any(ids>=512)):
        raise ValueError("invalid expert IDs")
    ranked = np.sort(ids, axis=1)
    if np.any(ranked[:,1:]==ranked[:,:-1]):
        raise ValueError("repeated expert within a position")


def audit(key, folder, dumps, archive, plan, tag="protected"):
    report = json.loads((folder/f"m5_stream_{tag}_{key}.json").read_bytes())
    c, results = report["control"], report["results"]
    if c["plan_sha256"] != hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest():
        raise ValueError("plan digest")
    if c["selected"] != plan["selected"] or len(set(c["selected"])) != 32:
        raise ValueError("expert selection")
    hold = key in json.loads((folder/"m5_stream_holdout.json").read_bytes())
    paired = {}
    suites = ("fare","dispatch")
    if key.startswith(("transfer_","breadth_")):
        suites += ("transfer",)
    if key.startswith("breadth_"):
        suites += ("breadth",)
    for suite in suites:
        paired.update(json.loads((folder/f"m5_stream_{suite}_ids.json").read_bytes()))
    if len(paired) != 8*len(suites) or len(set(paired.values())) != len(paired):
        raise ValueError("paired prompt overlap")
    if not hold and key not in paired and tag in {"blend", "header", "reserve"}:
        old = json.loads((folder/f"m5_stream_protected_{key}.json").read_bytes())
        for name in ("frequency","adaptive-all","lossless"):
            for mask, row in old["results"][name].items():
                if mask != "sensitivity_touch" and results[name][mask] != row:
                    raise ValueError(f"{name} drift in {mask}")
    if key in {"archive", "sv", "code", "tools"}:
        suffix = "" if key == "archive" else "_"+key
        baseline = json.loads((folder/f"m5_stream_suffix{suffix}.json").read_bytes())
        if any(c[k] != v for k,v in baseline["control"].items()):
            raise ValueError("control drift")
        for name in ("lossless", "adaptive-all"):
            for mask, old in baseline["results"][name].items():
                if results[name][mask] != old:
                    raise ValueError(f"{name} drift in {mask}")
    if key == "archive":
        dirs = []
        for i in range(1,5):
            d = archive/f"f{i}"
            dirs.extend([d, *sorted(d.glob("gen[0-9][0-9][0-9]"))])
    else:
        fixture = "hold_sv" if key == "fare_sv" else key
        dirs = [dumps/fixture]
        if key in paired:
            tokens = np.array(list(map(int,(dirs[0]/"ids.txt").read_text().split(","))), dtype="<i8")
            if (c["input_sha256"] != paired[key] or len(tokens) != c["positions"]
                    or hashlib.sha256(tokens.tobytes()).hexdigest() != paired[key]):
                raise ValueError("paired prompt mismatch")
        if hold:
            dirs += [dumps/key/f"gen{i:03d}" for i in range(12)]
            tokens = np.array(list(map(int,(dirs[0]/"ids.txt").read_text().split(","))), dtype="<i8")
            if c["input_sha256"] != hashlib.sha256(tokens.tobytes()).hexdigest():
                raise ValueError("prompt digest")
            pred = report["forced_top1"]
            ref = pred["original"]
            if len(ref) != 12 or ref != pred["lossless"] or len(tokens)+12 != c["positions"]:
                raise ValueError("invalid generation")
            saved = [int(np.load(d/"logits.npy")[-1].argmax()) for d in dirs[:-1]]
            if saved != ref:
                raise ValueError("reference top-1 drift")
        if c["fixture"] != fixture or any(c[k]["kl"] != 0 for k in ("current_tail_vs_archived","reconstructed_vs_archived_moe")):
            raise ValueError("fresh reference drift")
    ids = np.concatenate([np.load(d/"sub67_moe_topk_ids.npy") for d in dirs])
    check_routes(ids,c["positions"])
    if results["lossless"]["all"]["kl"] != 0:
        raise ValueError("identity or geometry")
    for policy, cfg in plan["policies"].items():
        compressed = set(plan["selected"]) - set(cfg["keep"])
        if len(compressed) != 24:
            raise ValueError("wrong expert count")
        size = 8*3203072 + sum(plan["records"][str(e)]["bytes"] for e in compressed)
        if size != cfg["payload_bytes"] or not math.isclose(1-size/(32*3203072),cfg["saving"]):
            raise ValueError("wrong payload")
        count = np.isin(ids,list(compressed))
        row = results[policy]
        touched = count.any(1).sum()
        if c[policy+"_compressed_calls"] != count.sum() or row.get(policy+"_touch",{}).get("n",0) != touched:
            raise ValueError("incorrect coverage")
        v = row["prompt_next"]
        if v["n"] != (81 if key == "archive" else len(ids)-len(dirs)):
            raise ValueError("label count")
        delta = math.expm1(v["nll_b"] - v["nll_a"])
        kl = row["all"]["kl"]
        gate = touched > 0 and kl <= .01 and delta <= .005 and cfg["saving"] >= .15
        if key in paired:
            body = report["labels"][policy]["body"]
            if body["n"] != len(tokens)-len(plan["header"]["tokens"])-1 or row["generation"]["n"] != 1:
                raise ValueError("paired label coverage")
            wrapper = report["labels"][policy]["wrapper"]
            net = sum(r["n"]*r["delta_nll"] for r in (body,wrapper))
            if body["n"]+wrapper["n"] != v["n"] or not math.isclose(
                    net, v["n"]*(v["nll_b"]-v["nll_a"]), abs_tol=1e-9):
                raise ValueError("paired NLL mismatch")
            same = row["generation"]["changes"] == 0
            print(key,policy,"first token",same,"body PPL delta %",round(body["ppl_pct"],4))
            gate = gate and same
        if hold:
            end = ref.index(2)+1 if 2 in ref else len(ref)
            if len(pred[policy]) != len(ref):
                raise ValueError("short predictions")
            same = pred[policy][:end] == ref[:end]
            print(key,policy,"greedy match",same,"through",end,"EOS",2 in ref)
            gate = gate and same
        print(key,policy,int(count.sum()),int(touched),f"{delta:+.4%}",f"{kl:.7f}",row["all"]["changes"],"pass" if gate else "fail")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("keys",nargs="*",default=["sv","code","tools","archive"])
    group = p.add_mutually_exclusive_group()
    for name in ("blend", "header", "reserve"):
        group.add_argument("--"+name, dest="tag", action="store_const", const=name)
    p.set_defaults(tag="protected")
    p.add_argument("--dumps",type=Path,default=Path(".stream-lab"))
    p.add_argument("--archive",type=Path,default=Path.home()/".cache/inferensmotor/mistral5-ref-out")
    args = p.parse_args()
    folder = Path(__file__).resolve().parent
    file = f"m5_stream_{args.tag}_plan.json" if args.tag != "protected" else "m5_stream_protection.json"
    plan = json.loads((folder/file).read_bytes())
    for key in args.keys:
        audit(key,folder,args.dumps,args.archive,plan,args.tag)
