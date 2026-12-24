"""Check CUDA free answer identities, completion, exposure and exact agreement."""
import argparse
import hashlib
import json
from pathlib import Path

from check_m5_free_fare import validate
from check_m5_mixed import load
from report_m5_transfer_answers import summarize

FOLDER = Path(__file__).resolve().parent


def report():
    keys = load("transfer_ids")
    targets = load("transfer_expected")
    if set(keys)!=set(targets) or len(set(keys.values()))!=8 or len(keys)!=8:
        raise ValueError("transfer fixtures")
    manifest = load("mixed_calibration")
    digest = hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    active = set(map(int,manifest["records"]))
    rows = {}
    for key,identity in keys.items():
        path = FOLDER/f"m5_stream_cuda_answer_{key}.json"
        if not path.exists():
            continue
        row = json.loads(path.read_bytes())
        panel = load("cuda_panel_"+key)
        for record in (row,panel):
            if (record["task"]!=key or record["input_sha256"]!=identity or
                    record["manifest_sha256"]!=digest or record["device"]!=panel["device"]):
                raise ValueError("unpaired CUDA results")
        if row["target_sha256"]!=hashlib.sha256(targets[key].encode()).hexdigest():
            raise ValueError("target drift")
        used = row["active"]
        if used!=sorted(set(used)) or not set(panel["active"])<=set(used)<=active:
            raise ValueError("expert coverage")
        normalized = {k.replace("mixed_","hybrid_"):v for k,v in row.items()}
        normalized.update(active_experts=len(used),visible_tokens_equal=row["visible_equal"])
        validate(normalized,len(panel["active"]),not panel["first_equal"])
        rows[key] = (normalized,panel["passed"])
    return summarize(rows,list(keys))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save",action="store_true")
    args = parser.parse_args()
    result = report()
    print(json.dumps(result,indent=2))
    if args.save:
        if result["pending"]:
            parser.error("incomplete CUDA panel")
        with (FOLDER/"m5_stream_cuda_answer_summary.json").open("x") as f:
            json.dump(result,f,indent=2,allow_nan=False)
            f.write("\n")
