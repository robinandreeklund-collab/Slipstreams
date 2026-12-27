"""Read archived M5 measurements only. No executable, model, logs or GPU required."""
import json
import math
from pathlib import Path
import re
from statistics import mean, median
import sys

BENCH = Path(__file__).resolve().parent
SPLIT_ORDER = (False, True, True, False)
GRID_ORDER = (64, 48, 96, 32, 32, 96, 48, 64)
# Each --ids request emits 256 tokens. serve_m5.cu excludes the first from decode.
DECODE_TOKENS = 255
MATCH = ("length", "digest", "logits", "choices")
TRAFFIC = ("misses", "fetch_bytes", "wide_bytes")


def read(tag, index):
    return json.loads((BENCH / f"m5_stream_cuda_{tag}_{index}.json").read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate(run, tag, arm, reference, control):
    strict = tag == "wideguard16"
    grid = tag == "splitgrid27"
    split = grid or arm
    mode, limit = ("balanced16", 16384) if strict else ("residentfull", 29000)
    expected = dict(guard_mode=mode, limit=limit, slots=2262, pressure="7.6",
                    threshold=4096, blocks=64, sparse=False, wide=True, early=True,
                    profile=False, split=split, input_sha256=reference["input_sha256"])
    for key, value in expected.items():
        require(run[key] == value, f"unexpected {key}")
    require(run.get("grid") == (arm if grid else None), "wrong split grid")
    require(run["sites"] == (reference["sites"] if split else []), "split sites")
    require(re.fullmatch("[0-9a-f]{64}", run["binary"]), "binary hash")
    if not grid:
        require(run["binary"] == reference["binary"], "binary differs from widesplit")
    if control:
        require(run["binary"] == control["binary"], "binary changed during sweep")
    idle = run.get("idle_mib", 0)
    if strict:
        require(0 < idle < 2100, "missing or excessive initial usage")
    usage = [sample[1] for sample in run["telemetry"]]
    require(usage and min(usage) > 0 and max(idle, *usage) == run["peak_mib"] < limit,
            "inconsistent or excessive sampled peak")
    require(len(run["rows"]) == 4, "expected four prompts")
    require(run["transfers"] == [r["wide_bytes"] for r in run["rows"]], "transfer trace")
    for row, ref in zip(run["rows"], reference["rows"], strict=True):
        require(all(row[k] == ref[k] for k in MATCH), f"reference mismatch at {row['length']}")
        require(0 < row["misses"] <= row["choices"] and min(row["fetch_bytes"], row["wide_bytes"]) > 0,
                "invalid traffic")
        for key in ("first_ms", "rate"):
            require(math.isfinite(row[key]) and row[key] > 0, f"invalid {key}")
    if grid or control:
        for row, base in zip(run["rows"], (reference if grid else control)["rows"], strict=True):
            require(all(row[k] == base[k] for k in TRAFFIC), f"traffic mismatch at {row['length']}")


def summarize(label, runs):
    rows = [row for run in runs for row in run["rows"]]
    rates = [row["rate"] for row in rows]
    pooled = len(rows) / sum(1 / rate for rate in rates)
    ttft = [row["first_ms"] for row in rows]
    peak = max(run["peak_mib"] for run in runs)
    print(f"  {label}: median {median(rates):.2f}, pooled {pooled:.2f}, min {min(rates):.1f} tok/s, "
          f"TTFT mean {mean(ttft):.1f} median {median(ttft):.1f} ms, sampled peak {peak} MiB")
    return pooled, mean(ttft), peak


def compare(label, baseline, candidate, base):
    pooled, first, peak = summarize(label, candidate)
    pairs = [(a, b) for left, right in zip(baseline, candidate, strict=True)
             for a, b in zip(left["rows"], right["rows"], strict=True)]
    rates = [b["rate"] - a["rate"] for a, b in pairs]
    times = [b["first_ms"] - a["first_ms"] for a, b in pairs]
    print(f"    paired median changes {median(rates):+.2f} tok/s, {median(times):+.1f} ms TTFT, "
          f"{sum(d > 0 for d in rates)}/{len(rates)} faster")
    print(f"    pooled change {pooled-base[0]:+.2f} tok/s ({100*(pooled/base[0]-1):+.2f}%), "
          f"mean TTFT change {first-base[1]:+.1f} ms, peak change {peak-base[2]:+d} MiB")


def report(tag, order):
    grid = tag == "splitgrid27"
    budget = "strict 16 GiB guard, idle <2100 MiB" if tag == "wideguard16" else "full device, 29000 MiB guard"
    print(f"{tag} ({budget})")
    ref = read("wide76" if grid else "widesplit", 1)
    require(ref["split"] and int(ref["sites"][0]) > 0 and len(ref["rows"]) == 4, "invalid split reference")
    require([r["length"] for r in ref["rows"]] == [2052, 2054, 2499, 2560], "prompt order")
    runs = []
    missing = []
    logs = set()
    control = None
    for i, arm in enumerate(order):
        try:
            run = read(tag, i)
        except FileNotFoundError:
            missing.append(i)
            continue
        validate(run, tag, arm, ref, control)
        control = control or run
        require(run["log"] not in logs, f"duplicate log at index {i}")
        logs.add(run["log"])
        runs.append(run)
    if missing:
        print(f"  incomplete ({len(runs)}/{len(order)} validated), missing indices {missing}")
        return
    # Match the first half in forward order and the second in reverse order.
    labels = ["64", "48", "96", "32"] if grid else ["unsplit", "split"]
    half = len(labels)
    arms = [[runs[i], runs[-1-i]] for i in range(half)]
    if tag == "wideguard16":
        print(f"  max idle {max(r['idle_mib'] for r in runs)} MiB, "
              f"minimum sampled headroom {16384-max(r['peak_mib'] for r in runs)} MiB")
    base = summarize(labels[0], arms[0])
    for label, candidate in zip(labels[1:], arms[1:], strict=True):
        compare(label, arms[0], candidate, base)


def main():
    print(f"Pooled decode uses {DECODE_TOKENS} tokens per request and rounded server rates.")
    failed = False
    for tag, order in (("wide76", SPLIT_ORDER), ("wideguard16", SPLIT_ORDER), ("splitgrid27", GRID_ORDER)):
        try:
            report(tag, order)
        except FileNotFoundError as error:
            print(f"  incomplete, missing reference {Path(error.filename).name}")
        except (ValueError, KeyError, TypeError, IndexError, AttributeError) as error:
            print(f"  invalid records for {tag}: {error}")
            failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
