"""Check consistency of compact free-running fare reports without raw answers."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def validate(row, minimum_experts, first_changed=False, *, maximum_experts=24):
    if type(row["active_experts"]) is not int or not 1 <= minimum_experts <= row["active_experts"] <= maximum_experts:
        raise ValueError("invalid exposure")
    for mode in ("reference","hybrid"):
        n = row[mode+"_steps"]
        eos = row[mode+"_eos"]
        correct = row[mode+"_correct"]
        if type(n) is not int or not 1 <= n <= 192 or type(eos) is not bool:
            raise ValueError("trace length")
        if eos and type(correct) is not bool:
            raise ValueError("missing answer check")
        if not eos and (correct is not None or n != 192):
            raise ValueError("invalid truncation")
    complete = row["reference_eos"] and row["hybrid_eos"]
    equal = row["visible_tokens_equal"]
    if (complete and type(equal) is not bool) or (not complete and equal is not None):
        raise ValueError("invalid answer comparison")
    if equal and row["reference_correct"] != row["hybrid_correct"]:
        raise ValueError("identical answers scored differently")
    first = row["first_difference"]
    if first_changed is not None and (first==0) != first_changed:
        raise ValueError("first prediction disagrees with prefill")
    if first is None:
        if (row["reference_steps"] != row["hybrid_steps"] or row["reference_eos"] != row["hybrid_eos"]
                or (complete and not equal)):
            raise ValueError("missing divergence")
    elif type(first) is not int or not 0 <= first < min(row["reference_steps"],row["hybrid_steps"]):
        raise ValueError("invalid divergence")
    elif complete and first+1 == row["reference_steps"] == row["hybrid_steps"]:
        raise ValueError("shared EOS cannot be the first difference")


def audit(key):
    folder = Path(__file__).resolve().parent
    def load(name):
        return json.loads((folder/f"m5_stream_{name}.json").read_bytes())
    plan = load("reserve_plan")
    row = load("free_"+key)
    control = load("reserve_"+key)["control"]
    transfer = key.startswith("transfer_")
    first_changed = False
    if transfer:
        sweep = load("sweep_"+key)
        target = load("transfer_expected")[key]
        if (row["target_sha256"]!=hashlib.sha256(target.encode()).hexdigest() or
                row["manifest_sha256"]!=sweep["restoration"]["manifest_sha256"]):
            raise ValueError("transfer manifest drift")
        first_changed = bool(sweep["results"]["sweep"]["generation"]["changes"])
    if row["input_sha256"] != load("transfer_ids" if transfer else "fare_ids")[key] or control["fixture"] != key:
        raise ValueError("prompt drift")
    if row["plan_sha256"] != hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest():
        raise ValueError("manifest drift")
    if any(row[k] != control[k] for k in ("input_sha256","plan_sha256")):
        raise ValueError("control drift")
    routes = np.load(folder.parent/".stream-lab"/key/"sub67_moe_topk_ids.npy")
    active = set(plan["selected"])-set(plan["policies"]["sensitivity"]["keep"])
    if routes.shape != (control["positions"],10) or np.isin(routes,list(active)).sum() != control["sensitivity_compressed_calls"]:
        raise ValueError("prefill exposure")
    validate(row,len(active.intersection(routes.ravel())),first_changed)
    print(key,"reference correct",row["reference_correct"],"hybrid correct",row["hybrid_correct"],
          "equal visible tokens",row["visible_tokens_equal"],"first difference",row["first_difference"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("keys",nargs="+")
    for key in parser.parse_args().keys:
        audit(key)
