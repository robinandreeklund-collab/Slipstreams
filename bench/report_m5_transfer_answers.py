"""Audit partial or complete transfer answers without displaying generated text."""
import argparse
import contextlib
import io
import json
from pathlib import Path

from check_m5_free_fare import audit
from check_m5_restore import audit as prompt_audit

FOLDER = Path(__file__).resolve().parent


def classify(row):
    if not row["reference_eos"]:
        return "both_truncated" if not row["hybrid_eos"] else "reference_truncated"
    if not row["hybrid_eos"]:
        return "hybrid_truncated"
    if row["reference_correct"]:
        return "both_correct" if row["hybrid_correct"] else "regression"
    return "hybrid_only_correct" if row["hybrid_correct"] else "both_incorrect"


def summarize(rows,keys):
    if not rows.keys()<=set(keys) or len(set(keys))!=len(keys):
        raise ValueError("unexpected task or duplicate")
    result = dict(total=len(keys),completed=len(rows),pending=[k for k in keys if k not in rows],
                  prompt_failures=[],equal_through_eos=[],equal_visible=[],outcomes={})
    for key,(row,prompt_passed) in rows.items():
        result["outcomes"].setdefault(classify(row),[]).append(key)
        if not prompt_passed:
            result["prompt_failures"].append(key)
        if row["reference_eos"] and row["hybrid_eos"]:
            if row["first_difference"] is None:
                result["equal_through_eos"].append(key)
            if row["visible_tokens_equal"]:
                result["equal_visible"].append(key)
    return result


def report():
    keys = json.loads((FOLDER/"m5_stream_transfer_ids.json").read_bytes())
    if set(keys)!={"transfer_"+k for k in "en sv de fr es zh ja ar".split()} or len(set(keys.values()))!=8:
        raise ValueError("task coverage")
    rows = {}
    for key in keys:
        path = FOLDER/f"m5_stream_free_{key}.json"
        if path.exists():
            with contextlib.redirect_stdout(io.StringIO()):
                audit(key)
                passed = prompt_audit(key,"sweep")
            rows[key] = (json.loads(path.read_bytes()),passed)
    return summarize(rows,list(keys))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save",action="store_true",help="write only the complete panel")
    args = parser.parse_args()
    result = report()
    print(json.dumps(result,indent=2))
    if args.save:
        if result["pending"]:
            parser.error("incomplete panel")
        with (FOLDER/"m5_stream_free_transfer_summary.json").open("x") as f:
            json.dump(result,f,indent=2,allow_nan=False)
            f.write("\n")
