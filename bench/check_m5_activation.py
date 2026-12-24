"""Read-only validation of controls and calibration reproducibility."""
import json
import math
from pathlib import Path


def audit(folder):
    records = {}
    common = None
    for key in ("sv", "code", "tools", "archive"):
        stem = "m5_stream_suffix" + ("" if key == "archive" else "_"+key)
        old = json.loads((folder/(stem+".json")).read_bytes())
        new = json.loads((folder/f"m5_stream_activation_{key}.json").read_bytes())
        control = new["control"]
        if any(new[group][k] != v for group in old for k,v in old[group].items()):
            raise ValueError(f"{key} baseline drift")
        if new["results"]["lossless"]["all"]["kl"] != 0:
            raise ValueError("identity control")
        fingerprint = control["calibration_ids_sha256"], control["selected"]
        if common is not None and common != fingerprint:
            raise ValueError("mismatched selection or calibration")
        common = fingerprint
        if len(control["records"]) != control["active_experts"]:
            raise ValueError("missing records")
        for expert, pair in control["records"].items():
            if int(expert) not in common[1] or records.setdefault(expert, pair) != pair:
                raise ValueError(f"record drift at expert {expert}")
            if pair["adaptive"]["bytes"] != pair["activation"]["bytes"]:
                raise ValueError("record size mismatch")
        t = new["results"]["activation"]
        labels = t["prompt_next"]
        delta = math.expm1(labels["nll_b"] - labels["nll_a"])
        kl = t["all"]["kl"]
        print(key, labels["n"], f"{delta:+.4%}", f"{kl:.7f}", t["all"]["changes"],
              "pass" if delta <= .005 and kl <= .01 else "fail")
    print("Distinct active experts",len(records))


if __name__ == "__main__":
    audit(Path(__file__).resolve().parent)
