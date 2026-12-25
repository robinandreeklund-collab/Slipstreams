"""Audit and summarize mirrored fresh-process timings. No model execution."""
import json
from pathlib import Path
import sys
from statistics import median


def report(budget, combined=False, *, file_read=False):
    if file_read and not combined:
        raise ValueError("file reader requires combined path")
    tag = "fileread" if file_read else "combined" if combined else "prefaudit"
    series = "readct" if file_read else "comboct" if combined else "prefcold"
    if budget not in ("full", "compact"):
        raise ValueError(budget)
    audit = json.loads(Path(f"bench/m5_stream_cuda_{tag}.json").read_bytes())
    refs = [r for r in audit["rows"] if not r["side"]]
    if len(refs) != 4:
        raise ValueError("unexpected route audit")
    pairs = []
    for j, (i, ref) in enumerate(zip((1, 3, 4, 7), refs, strict=True)):
        rows = []
        for k in range(4):
            path = Path(f"bench/m5_stream_cuda_{series}{budget}_{i}_{k}.json")
            r = json.loads(path.read_bytes())
            side = (k in (1, 2)) ^ bool(j % 2)
            if ((r["binary"], r["budget"], r["index"], r["position"], r["side"]) !=
                    (audit["binary"], budget, i, k, side)
                    or any(r[x] != ref[x] for x in ("task", "prompt", "choices", "output_sha256"))
                    or (budget == "full" and r["misses"] != ref["misses"])
                    or not 0 < max(s[1] for s in r["telemetry"]) <= r["peak_mib"] < (29000 if budget == "full" else 16384)
                    or not 0 < r["prefill"] < r["cold"] or not 0 < r["n"] <= 95 or not r["decode"] > 0):
                raise ValueError(f"unmatched record {path}")
            if rows and any(rows[0][x] != r[x] for x in ("n", "misses")):
                raise ValueError(f"unmatched pair {path}")
            if combined:
                e=r["evidence"]
                if (e.get("file_read",False)!=(file_read and side) or e["file_order"]!=side or (e["wide_forks"]>0)!=side or (e["split_sites"]>0)!=side
                        or not 0<e["fill_s"]<r["cold"]-r["prefill"]):
                    raise ValueError(f"missing combined evidence {path}")
                r["fill_s"]=e["fill_s"]
                r["end_to_end"]=r["cold"]+r["decode"]
            rows.append(r)
        pairs.extend(sorted(rows[k:k+2], key=lambda r: r["side"]) for k in (0, 2))
    if len({r["log"] for pair in pairs for r in pair}) != 16:
        raise ValueError("repeated process")
    print(budget, "peak MiB", max(r["peak_mib"] for pair in pairs for r in pair))
    for k in range(0, 8, 2):
        print(pairs[k][0]["task"], "prefill %", [round(100*(b["prefill"]/a["prefill"]-1), 2)
                                                   for a,b in pairs[k:k+2]])
    metrics=("prefill", "cold", "decode")
    if combined:
        metrics+=("fill_s","end_to_end")
    for metric in metrics:
        values = []
        for arm in zip(*pairs):
            elapsed = sum(r[metric] for r in arm)
            values.append(sum(r["n"] for r in arm)/elapsed if metric == "decode" else elapsed/len(arm))
        print(metric, "tok/s" if metric == "decode" else "s", [round(v, 4) for v in values],
              "change %", round(100*(values[1]/values[0]-1), 2), "wins",
              sum(b[metric] < a[metric] for a,b in pairs), "/8")
        if metric != "decode":
            print("median paired change %",round(median(100*(b[metric]/a[metric]-1) for a,b in pairs),2))


if __name__ == "__main__":
    report(sys.argv[1])
