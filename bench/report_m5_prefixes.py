"""Audit synchronized short prefixes and save metrics without token traces."""
import argparse
import json
from pathlib import Path

from check_m5_restore import audit


def summarize(tag):
    root = Path(__file__).resolve().parents[1]
    result = {}
    for key in ("code","tool","sv"):
        audit("hold_"+key,tag)
        report = json.loads((root/".stream-lab"/f"{tag}_hold_{key}.json").read_bytes())
        pred = report.pop("forced_top1")
        if len(pred["original"])!=12 or len(pred[tag])!=12:
            raise ValueError("unexpected horizon")
        report["prefix_check"] = dict(steps=12,equal=pred["original"]==pred[tag])
        result[key] = report
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag",choices=["moments","sweep"],required=True)
    tag = parser.parse_args().tag
    output = Path(__file__).with_name(f"m5_stream_{tag}_prefixes.json")
    data = summarize(tag)
    if output.exists():
        if data!=json.loads(output.read_bytes()):
            raise ValueError("frozen prefix summary drift")
    else:
        with output.open("x") as f:
            json.dump(data,f,indent=2,allow_nan=False)
            f.write("\n")
