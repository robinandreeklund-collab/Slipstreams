#!/usr/bin/env python3
"""Compare repeated off/on ABBA measurement JSONL files without printing text."""
import argparse
import json
import math
import statistics
import sys
from pathlib import Path

ARMS = ("off1", "on1", "on2", "off2")
TIMES = ("first", "visible", "wall")


def load(path):
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return group_rows(rows)


def group_rows(rows):
    if any(row.get("label") not in ARMS for row in rows):
        raise ValueError("unexpected label")
    result = {arm: [r for r in rows if r["label"] == arm] for arm in ARMS}
    for arm, selected in result.items():
        if not selected:
            raise ValueError(f"missing arm {arm}")
        if [row.get("i") for row in selected] != list(range(len(selected))):
            raise ValueError(f"{arm}: incomplete or unordered indices")
    if len({len(arm) for arm in result.values()}) != 1:
        raise ValueError("arms have different repeat counts")
    if [r["label"] for r in rows] != [a for a in ARMS for _ in result[a]]:
        raise ValueError("interleaved arm order")
    return result


def signature(row):
    usage = row["usage"]
    parts = row.get("parts")
    if not isinstance(parts, list) or len(parts) != 2 or not all(isinstance(p, str) for p in parts):
        raise ValueError("expected separate reasoning and answer channels")
    for key in ("first", "wall", "visible"):
        if key == "visible" and row.get(key) is None:
            continue
        if not isinstance(row.get(key), (int, float)) or not math.isfinite(row[key]) or row[key] < 0:
            raise ValueError(f"invalid {key} timing")
    if not math.isfinite(usage["decode_ms"]) or usage["decode_ms"] < 0:
        raise ValueError("invalid decode time")
    if row.get("finish") not in ("stop", "length"):
        raise ValueError("invalid finish reason")
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        if type(usage.get(key)) is not int or usage[key] <= 0:
            raise ValueError(f"invalid {key}")
    if usage["total_tokens"] != usage["prompt_tokens"] + usage["completion_tokens"]:
        raise ValueError("invalid total token count")
    return (row.get("parts"), row.get("finish"), usage.get("prompt_tokens"),
            usage.get("completion_tokens"), usage.get("total_tokens"))


def percentile95(values):
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(.95 * len(ordered)) - 1)]


def compare(runs):
    n = len(runs["off1"])
    mismatches = []
    for i in range(n):
        refs = [signature(runs[arm][i]) for arm in ARMS]
        if any(value != refs[0] for value in refs[1:]):
            mismatches.append(i)
    if mismatches:
        raise ValueError(f"exact output/token/finish mismatch at indices {mismatches}")
    print(f"Validated {n * 4} rows: exact visible parts, finish reason, and token counts match.")
    for arm in ARMS:
        rows = runs[arm]
        generated = sum(max(r["usage"]["completion_tokens"] - 1, 0) for r in rows)
        decode_ms = sum(r["usage"]["decode_ms"] for r in rows)
        pooled = generated * 1000 / decode_ms if decode_ms else 0
        empty = sum(len(r.get("parts") or []) < 2 or not str(r["parts"][1]).strip() for r in rows)
        trunc = sum(r.get("finish") == "length" for r in rows)
        print(f"{arm}: pooled_decode_tok_s={pooled:.2f} empty_visible={empty} truncations={trunc}")
        for key in TIMES:
            vals = [1000 * r[key] for r in rows if r.get(key) is not None]
            med = statistics.median(vals) if vals else None
            p95 = percentile95(vals)
            print(f"  {key}_ms median={med if med is not None else 'NA'} p95={p95 if p95 is not None else 'NA'} n={len(vals)}")
    orders = (("AB", "off1", "on1"), ("BA", "off2", "on2"))
    print("paired_order,metric,off_ms,on_ms,delta_ms,sign")
    for order, off, on in orders:
        for metric in TIMES:
            pairs = [(a[metric], b[metric]) for a, b in zip(runs[off], runs[on])
                     if a.get(metric) is not None and b.get(metric) is not None]
            a, b = [x for x, _ in pairs], [y for _, y in pairs]
            if not pairs:
                print(f"{order},{metric},NA,NA,NA,NA")
                continue
            av, bv = statistics.median(a) * 1000, statistics.median(b) * 1000
            delta = bv - av
            print(f"{order},{metric},{av:.3f},{bv:.3f},{delta:.3f},{'+' if delta > 0 else '-' if delta < 0 else '0'}")


def selftest():
    def row(label, i, text="ok"):
        return dict(label=label, i=i, parts=["reasoning", text], finish="stop", first=.1, visible=.2, wall=.3,
                    usage=dict(prompt_tokens=5, completion_tokens=1, total_tokens=6, decode_ms=5))
    good = {arm: [row(arm, 0)] for arm in ARMS}
    compare(good)
    bad = {arm: [row(arm, 0)] for arm in ARMS}
    bad["on2"][0]["parts"][1] = "different"
    try:
        compare(bad)
    except ValueError as exc:
        assert "mismatch" in str(exc)
    else:
        raise AssertionError("mismatch was accepted")
    try:
        group_rows([good[arm][0] for arm in ARMS[:-1]])
    except ValueError as exc:
        assert "missing arm" in str(exc)
    else:
        raise AssertionError("missing arm was accepted")
    empty = {arm: [row(arm, 0, "  ")] for arm in ARMS}
    assert sum(len(r.get("parts") or []) < 2 or not str(r["parts"][1]).strip() for arm in empty.values() for r in arm) == 4
    no_timing = {arm: [row(arm, 0)] for arm in ARMS}
    for arm in ARMS:
        no_timing[arm][0]["visible"] = None
    compare(no_timing)
    print("selftest passed: mismatch and missing arm rejected")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("measurements", nargs="?", type=Path)
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        selftest()
        return
    if args.measurements is None:
        parser.error("measurements JSONL path required")
    compare(load(args.measurements))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1)
