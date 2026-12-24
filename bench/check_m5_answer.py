"""Audit greedy prefixes through EOS. Never execute or print model output."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def visible(tokens):
    if not tokens or tokens[-1] != 2 or 2 in tokens[:-1]:
        raise ValueError("not a complete generation")
    body = tokens[:-1]
    if 34 in body or 35 in body:
        if body[0] != 34 or body.count(34) != 1 or body.count(35) != 1:
            raise ValueError("malformed reasoning delimiters")
        body = body[body.index(35)+1:]
    return body


def correct(key, text):
    if key == "sv":
        return text.strip() == "235"
    if key == "code":
        return text.strip() == "items[-1]"
    if key == "tool":
        return text == '{"name":"lookup","id":714}'
    raise ValueError(key)


def agreement(ref, candidate, eos):
    if len(ref) != len(candidate):
        raise ValueError("incomplete replay")
    first = next((i for i,(a,b) in enumerate(zip(ref,candidate)) if a != b), None)
    return dict(first_difference=first, equal_through_eos=eos and first is None)


def audit(key):
    from mistral_common.tokens.tokenizers.tekken import Tekkenizer
    folder = Path(__file__).resolve().parent
    lab = folder.parent/".stream-lab"
    d = lab/f"answer_{key}"
    done = json.loads((d/"complete.json").read_bytes())
    report = json.loads((lab/f"answer_{key}-replay.json").read_bytes())
    prior = json.loads((folder/f"m5_stream_reserve_hold_{key}.json").read_bytes())
    ctl = report["control"]
    for field in ("plan_sha256","input_sha256","selected"):
        if ctl[field] != prior["control"][field]:
            raise ValueError(f"{field} drift")
    for field in ("current_tail_vs_archived","reconstructed_vs_archived_moe"):
        if ctl[field]["kl"] != 0:
            raise ValueError("reference mismatch")
    tokenizer = Tekkenizer.from_file(Path.home()/".cache/inferensmotor/mistral5-nano-release/tekken.json")
    plan = json.loads((folder/"m5_stream_reserve_plan.json").read_bytes())
    if hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest() != ctl["plan_sha256"]:
        raise ValueError("plan mismatch")
    prompt = json.loads((folder/"m5_stream_holdout.json").read_bytes())["hold_"+key]
    ids = plan["header"]["tokens"]+tokenizer.encode(prompt,bos=False,eos=False)+[4]
    if hashlib.sha256(np.array(ids,dtype="<i8").tobytes()).hexdigest() != ctl["input_sha256"]:
        raise ValueError("prompt mismatch")
    steps = done["steps"]
    if ctl["positions"] != len(ids)+steps or ctl["fixture"] != d.name:
        raise ValueError("fixture mismatch")
    pred = report["forced_top1"]
    ref = pred["original"]
    paths = [d]+[d/f"gen{i:03d}" for i in range(steps-1)]
    # The last prompt row predicts the first token. Exclude the post-EOS row.
    routes = np.concatenate([np.load(p/"sub67_moe_topk_ids.npy")[-1:] for p in paths])
    if routes.shape != (steps,10):
        raise ValueError("prediction route coverage")
    if ref != [int(np.load(p/"logits.npy")[-1].argmax()) for p in paths]:
        raise ValueError("greedy reference drift")
    if pred["lossless"] != ref or report["results"]["lossless"]["all"]["kl"] != 0:
        raise ValueError("lossless drift")
    if done["eos"] != (2 in ref) or tokenizer.eos_id != 2:
        raise ValueError("EOS mismatch")
    for name,prefix in prior["forced_top1"].items():
        if pred[name][:12] != prefix:
            raise ValueError(f"{name} prefix mismatch")
    result = dict(steps=steps,eos=done["eos"],input_sha256=ctl["input_sha256"],
                  plan_sha256=ctl["plan_sha256"],reference_correct=None,policies={})
    if done["eos"]:
        result["reference_correct"] = correct(key,tokenizer.decode(visible(ref)))
    for name,sequence in pred.items():
        if name == "original":
            continue
        row = agreement(ref,sequence,done["eos"])
        keep = plan["policies"].get(name,{}).get("keep",[])
        compressed = set(plan["selected"])-set(keep) if name != "lossless" else set()
        touched = np.isin(routes, list(compressed))
        row["compressed_calls"] = int(touched.sum())
        row["exposed_steps"] = int(touched.any(1).sum())
        row["verified_correct"] = result["reference_correct"] if row["equal_through_eos"] else None
        result["policies"][name] = row
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key",choices=["sv","tool","code"])
    args = p.parse_args()
    summary = audit(args.key)
    print(summary)
    with Path(f"bench/m5_stream_answer_{args.key}.json").open("x") as f:
        json.dump(summary,f,indent=2,allow_nan=False)
        f.write("\n")
