"""Check restoration against frozen paired controls before scoring."""
import hashlib
import json
import math
from pathlib import Path
import argparse


def audit(key,tag="restore"):
    folder = Path(__file__).resolve().parent
    def load(name):
        return json.loads((folder/f"m5_stream_{name}.json").read_bytes())
    original = load("reserve_"+key)
    new = load(tag+"_"+key)
    mode = "restore-weighted" if tag == "restore" else "propagated"
    manifest = load(tag+"_calibration")
    expected = dict(payload_bytes=manifest["payload"][mode],
                    calibration_sha256=load("reserve_plan")["calibration_ids_sha256"],
                    manifest_sha256=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest())
    if new.pop("restoration") != expected:
        raise ValueError("restoration identity")
    if new.pop("locality") != load("fare_locality")[key]:
        raise ValueError("baseline locality drift")
    result = new["results"].pop(mode)
    labels = new["labels"].pop(mode)
    if new != original:
        raise ValueError("baseline drift")
    for mask,row in original["results"]["sensitivity"].items():
        if result[mask]["n"] != row["n"]:
            raise ValueError("exposure mismatch")
    v = result["prompt_next"]
    delta = math.expm1(v["nll_b"]-v["nll_a"])
    if not math.isclose(delta*100,labels["all"]["ppl_pct"],abs_tol=1e-10):
        raise ValueError("label disagreement")
    kl = result["all"]["kl"]
    first = result["generation"]["changes"] == 0
    passed = (first and result["sensitivity_touch"]["n"] > 0 and kl <= .01
              and delta <= .005 and expected["payload_bytes"] <= 32*3203072*.85)
    print(key,f"{delta:+.4%}",f"{kl:.7f}",first,"pass" if passed else "fail")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag",choices=["restore","propagated"],default="restore")
    parser.add_argument("keys",nargs="*")
    args = parser.parse_args()
    for key in args.keys or json.loads(Path(__file__).with_name("m5_stream_fare_ids.json").read_bytes()):
        audit(key,args.tag)
