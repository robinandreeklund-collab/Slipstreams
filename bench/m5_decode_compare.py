"""Compare single-pass Mistral decode logs. No engine execution or network access.

Inputs are Basalt bench logs (-t conv,struct,prose), Slipstream HTTP client
logs and their text directories, and the two directories of prompt ID files.
Report throughput only. Different engines need not produce identical text.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re

CASES = ("conv", "struct", "prose")
B_ROW = re.compile(r"^\s*run\s+(\d+)\s+(conv|struct|prose)\s+([\d.]+) tok/s,\s*(\d+) tokens\s*$")
S_ROW = re.compile(r"^(conv|struct|prose): (\d+) tokens \((\w+)\), server ([\d.]+) tok/s,")


def rates(path, basalt):
    rows = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        match = (B_ROW if basalt else S_ROW).match(line)
        if not match:
            continue
        if basalt:
            run, case, speed, count = match.groups()
            if run != "1":
                raise ValueError(f"{path}: expected a single run")
        else:
            case, count, reason, speed = match.groups()
            if reason not in ("stop", "length"):
                raise ValueError(f"{path}: invalid finish reason {reason}")
        rate, n = float(speed), int(count)
        if case in rows or not math.isfinite(rate) or rate <= 0 or n <= 0:
            raise ValueError(f"{path}: invalid or duplicate {case}")
        rows[case] = {"tokens": n, "tok_s": rate}
    if set(rows) != set(CASES):
        raise ValueError(f"{path}: incomplete run")
    return rows


def compare(args):
    b0, b4 = [rates(path, True) for path in args.basalt]
    s0, s1 = [rates(path, False) for path in args.slipstream]
    result = {}
    for case in CASES:
        left, right = [
            [int(v) for v in (folder / f"{case}.ids").read_text().strip().split(",")]
            for folder in args.prompts
        ]
        if not left or left != right:
            raise ValueError(f"{case}: prompt mismatch")
        if s0[case]["tokens"] != s1[case]["tokens"]:
            raise ValueError(f"{case}: Slipstream token count changed")
        a, b = [(folder / f"{case}.txt").read_bytes() for folder in args.texts]
        if not a or a != b:
            raise ValueError(f"{case}: Slipstream text changed")
        result[case] = {
            "prompt_tokens": len(left),
            "slipstream_text_sha256": hashlib.sha256(a).hexdigest(),
            "slipstream_plain": s0[case],
            "slipstream_spec": s1[case],
            "basalt_plain": b0[case],
            "basalt_spec": b4[case],
            "slipstream_spec_gain_pct": gain(s0[case], s1[case]),
            "basalt_spec_gain_pct": gain(b0[case], b4[case]),
            "increase_to_match_plain_pct": gain(s0[case], b0[case]),
            "increase_to_match_spec_pct": gain(s1[case], b4[case]),
        }
    return result


def gain(a, b):
    return round(100 * (b["tok_s"] / a["tok_s"] - 1), 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("basalt", "slipstream", "texts", "prompts"):
        pair = ("BASALT", "SLIPSTREAM") if name == "prompts" else ("PLAIN", "SPEC")
        parser.add_argument("--" + name, type=Path, nargs=2, required=True, metavar=pair)
    print(json.dumps(compare(parser.parse_args()), indent=2))
