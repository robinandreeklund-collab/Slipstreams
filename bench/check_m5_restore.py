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
    if key.startswith("hold_") and tag in ("moments","sweep","mixed"):
        new = json.loads((folder.parent/".stream-lab"/f"{tag}_{key}.json").read_bytes())
    else:
        new = load(tag+"_"+key)
    mode = "restore-weighted" if tag == "restore" else tag
    manifest = load(tag+"_calibration")
    if tag=="mixed":
        from check_m5_mixed import audit as check_mixed
        verdict = check_mixed(manifest,load("sweep_calibration"),load("reserve_plan"))
        if not verdict["passed"]:
            raise ValueError("mixed did not improve both calibration traces")
    expected = dict(payload_bytes=manifest["payload"][mode],
                    calibration_sha256=load("reserve_plan")["calibration_ids_sha256"],
                    manifest_sha256=hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest())
    if key.startswith(("transfer_","breadth_")):
        ctl = new["control"]
        if ctl["fixture"]!=key or ctl["input_sha256"]!=load(key.split("_")[0]+"_ids")[key]:
            raise ValueError("panel identity drift")
        if any(ctl[k]["kl"]!=0 for k in ("current_tail_vs_archived","reconstructed_vs_archived_moe")):
            raise ValueError("panel control drift")
    if new.pop("restoration") != expected:
        raise ValueError("restoration identity")
    if key.startswith("fare_") and "locality" not in original and new.pop("locality") != load("fare_locality")[key]:
        raise ValueError("baseline locality drift")
    result = new["results"].pop(mode)
    labels = new["labels"].pop(mode)
    continuation = None
    if "forced_top1" in original:
        ref = original["forced_top1"]["original"]
        pred = new["forced_top1"].pop(mode)
        if len(pred)!=len(ref):
            raise ValueError("continuation length")
        continuation = pred==ref
    if new != original:
        raise ValueError("baseline drift")
    if set(result)!=set(original["results"]["sensitivity"]):
        raise ValueError("coverage masks changed")
    for mask,row in original["results"]["sensitivity"].items():
        if result[mask]["n"] != row["n"]:
            raise ValueError("exposure mismatch")
    v = result["prompt_next"]
    delta = math.expm1(v["nll_b"]-v["nll_a"])
    if not math.isclose(delta*100,labels["all"]["ppl_pct"],abs_tol=1e-10):
        raise ValueError("label disagreement")
    for group in ("all","body","wrapper"):
        if group=="wrapper" and group not in original["labels"]["sensitivity"]:
            continue
        if labels[group]["n"] != original["labels"]["sensitivity"][group]["n"]:
            raise ValueError("label coverage drift")
    total = sum(labels[k]["n"]*labels[k]["delta_nll"] for k in ("body","wrapper") if k in labels)
    if not math.isclose(total,(v["nll_b"]-v["nll_a"])*v["n"],abs_tol=1e-9):
        raise ValueError("body plus wrapper drift")
    if v["nll_a"] != original["results"]["sensitivity"]["prompt_next"]["nll_a"]:
        raise ValueError("reference NLL drift")
    kl = result["all"]["kl"]
    first = result["generation"]["changes"] == 0 if key!="archive" else None
    if continuation is not None:
        first = continuation
    passed = (first is not False and result.get("sensitivity_touch",{}).get("n",0) > 0 and kl <= .01
              and delta <= .005 and expected["payload_bytes"] <= 32*3203072*.85)
    print(key,f"{delta:+.4%}",f"{kl:.7f}",first,"pass" if passed else "fail")
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag",choices=["restore","propagated","moments","sweep","mixed"],default="restore")
    parser.add_argument("keys",nargs="*")
    args = parser.parse_args()
    suites = ["fare","dispatch"] if args.tag in ("moments","sweep","mixed") else ["fare"]
    keys = [k for suite in suites for k in json.loads(Path(__file__).with_name(f"m5_stream_{suite}_ids.json").read_bytes())]
    for key in args.keys or keys:
        audit(key,args.tag)
