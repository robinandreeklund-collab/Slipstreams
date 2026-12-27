"""Summarize already captured CUDA runs. No launch or inference fallback."""
import argparse
import json
from pathlib import Path
from check_m5_cuda_widefour27 import profile, compare


def elapsed(row):
    return (row["generated"]-1)/row["rate"] + row["first_ms"]/1000


def report(series):
    desktop = series == "fulleight27"
    multi = series == "multieight16"
    gated = multi or series.startswith("gate")
    compact = multi or series == "gateeight16"
    profile(None, gated=gated, compact=compact, desktop=desktop, multi=multi)
    paired = []
    for reverse in (False, True):
        arms = compare(None, reverse=reverse, four=True, wide=True,
                       eight=True, gated=gated, compact=compact, desktop=desktop, multi=multi)
        paired.extend(zip(arms[0], arms[1], strict=True))
    if len(paired) != (32 if multi else 24) or any(
        any(a[k] != b[k] for k in ("digest", "generated", "length", "logits", "eos"))
        for a,b in paired
    ):
        raise ValueError("unmatched ABBA/BAAB outputs")
    timings = [json.loads(Path(f"bench/m5_stream_cuda_{series}_{i}.json").read_bytes())
               for i in range(2,10)]
    for mode in (0,1):
        peaks = [run["peak_mib"] for run in timings if run["byte_mode"] == mode]
        print("mode",mode,"device peaks MiB",peaks)
        rows = [pair[mode] for pair in paired]
        n = len(rows)
        seconds = sum((r["generated"]-1)/r["rate"] for r in rows)
        print(series, mode, "decode", round(sum(r["generated"]-1 for r in rows)/seconds,2),
              "min", min(r["rate"] for r in rows), "above100", sum(r["rate"]>100 for r in rows),
              "prompt/TTFT", round(1000*sum(r["length"] for r in rows)/sum(r["first_ms"] for r in rows)),
              "TTFT ms", round(sum(r["first_ms"] for r in rows)/n,2),
              "total s", round(sum(map(elapsed,rows))/n,3))
    print("wins of",len(paired),"decode",sum(b["rate"]>a["rate"] for a,b in paired),
          "total",sum(elapsed(b)<elapsed(a) for a,b in paired))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("series", choices=("multieight16","fulleight27","wideeight27","gateeight27","gateeight16"))
    report(parser.parse_args().series)
