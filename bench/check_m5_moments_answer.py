"""Audit full moment-selector traces against both reserve and 12-step controls."""
import argparse
import hashlib
import json
from pathlib import Path

from check_m5_answer import agreement, audit


def compare(key,tag="moments"):
    folder = Path(__file__).resolve().parent
    lab = folder.parent/".stream-lab"
    def load(name):
        return json.loads((lab/name).read_bytes())
    summary = audit(key)
    if summary != json.loads((folder/f"m5_stream_answer_{key}.json").read_bytes()):
        raise ValueError("answer audit drift")
    report = load(f"answer_{key}-{tag}.json")
    baseline = load(f"answer_{key}-replay.json")
    prior = load(f"{tag}_hold_{key}.json")
    manifest = json.loads((folder/f"m5_stream_{tag}_calibration.json").read_bytes())
    identity = report.pop("restoration")
    if (identity!=prior["restoration"] or identity["manifest_sha256"]!=hashlib.sha256(
            json.dumps(manifest,sort_keys=True).encode()).hexdigest()):
        raise ValueError("manifest mismatch")
    pred = report["forced_top1"].pop(tag)
    labels = report["labels"].pop(tag)
    scores = report["results"].pop(tag)
    if report!=baseline:
        raise ValueError("baseline changed")
    if (pred[:12]!=prior["forced_top1"][tag] or
            scores["prompt_next"]!=prior["results"][tag]["prompt_next"] or
            labels!=prior["labels"][tag]):
        raise ValueError("prefix mismatch")
    if scores["sensitivity_touch"]["n"]!=baseline["results"]["sensitivity"]["sensitivity_touch"]["n"]:
        raise ValueError("exposure mismatch")
    row = agreement(baseline["forced_top1"]["original"],pred,summary["eos"])
    row.update(reference_steps=summary["steps"],reference_correct=summary["reference_correct"],
               verified_correct=summary["reference_correct"] if row["equal_through_eos"] else None,
               input_sha256=summary["input_sha256"],manifest_sha256=identity["manifest_sha256"],
               exposed_steps=summary["policies"]["sensitivity"]["exposed_steps"],
               compressed_calls=summary["policies"]["sensitivity"]["compressed_calls"])
    return row


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key",choices=["code","tool","sv"])
    p.add_argument("--tag",choices=["moments","sweep"],default="moments")
    args = p.parse_args()
    key = args.key
    result = compare(key,args.tag)
    print(key,result["reference_steps"],result["first_difference"],result["verified_correct"])
    with Path(f"bench/m5_stream_{args.tag}_answer_{key}.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
