"""Audit protected-layer generation vs unmodified CUDA, including incomplete answers."""
import argparse
import hashlib
import json
from pathlib import Path

from check_m5_free_fare import validate
from check_m5_mixed import load


def report():
    keep = load("cuda_layerprotect")["keep"]
    records = {e:v for e,v in load("cuda_momentpack")["experts"].items() if int(e) not in keep}
    identity = hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest()
    allowed = set(map(int,records))
    ids = load("transfer_ids")
    targets = load("transfer_expected")
    if len(allowed)!=380 or set(ids)!=set(targets) or len(set(ids.values()))!=8:
        raise ValueError("manifest or fixture count")
    rows = {}
    keys = ["code","tool","sv",*ids]
    for key in keys:
        path = Path(__file__).with_name(f"m5_stream_cuda_layeranswer_{key}.json")
        if not path.exists():
            continue
        row = json.loads(path.read_bytes())
        prior = load("cuda_answer_"+key)
        fields = ("input_sha256","reference_steps","reference_correct","reference_eos","device","task")
        if row["task"]!=key or row["manifest_sha256"]!=identity or any(row[k]!=prior[k] for k in fields):
            raise ValueError("unmatched control: "+key)
        used = row["active"]
        if used!=sorted(set(used)) or not set(used)<=allowed:
            raise ValueError("unexpected experts")
        minimum,first = 1,None
        if key in ids:
            panel = load("cuda_momentpanel_"+key)
            if (panel["manifest_sha256"]!=identity or not set(panel["active"])<=set(used)
                    or row["input_sha256"]!=ids[key] or panel["input_sha256"]!=ids[key]
                    or row["target_sha256"]!=hashlib.sha256(targets[key].encode()).hexdigest()):
                raise ValueError("transfer mismatch")
            minimum,first = len(panel["active"]),not panel["first_equal"]
        gen = {k.replace("mixed_","hybrid_"):v for k,v in row.items()}
        gen.update(active_experts=len(used),visible_tokens_equal=row["visible_equal"])
        validate(gen,minimum,first,maximum_experts=len(allowed))
        rows[key] = row
    return dict(completed=len(rows),pending=[k for k in keys if k not in rows],
                candidate_correct=sum(r["mixed_correct"] is True for r in rows.values()),
                reference_correct=sum(r["reference_correct"] is True for r in rows.values()),
                identical=sum(r["visible_equal"] is True for r in rows.values()),
                changed=[k for k,r in rows.items() if r["visible_equal"] is False],
                incomplete={side:[k for k,r in rows.items() if not r[side+"_eos"]]
                            for side in ("reference","mixed")},
                wrong=[k for k,r in rows.items() if r["mixed_correct"] is False])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save",action="store_true")
    args = parser.parse_args()
    result = report()
    print(json.dumps(result,indent=2))
    if args.save:
        if result["pending"]:
            parser.error("incomplete")
        with Path(__file__).with_name("m5_stream_cuda_layeranswer_summary.json").open("x") as f:
            json.dump(result,f,indent=2,allow_nan=False)
            f.write("\n")
