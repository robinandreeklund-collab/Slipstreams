"""Offline summaries of complete W2 CLI quartets. Never fill gaps from another run."""
import json
from pathlib import Path
import sys


def report(budget,arm="w2cli"):
    if arm not in ("w2cli","w2target","w2gate"):
        raise ValueError(arm)
    if budget not in ("full","16"):
        raise ValueError(budget)
    runs=[json.loads(Path(f"bench/m5_stream_cuda_{arm}{budget}_{i}.json").read_bytes()) for i in range(4)]
    if (len({r["binary"] for r in runs})!=1 or [r["partial"] for r in runs]!=[True,False,False,True]
        or any(len(r["rows"])!=16 or r["slots"]!=(5974 if budget=="full" else 2436) for r in runs)):
        raise ValueError("unmatched quartet")
    baseline=json.loads(Path(f"bench/m5_stream_cuda_fixdoc{budget}_1.json").read_bytes())["rows"]
    for rows in zip(baseline,*(r["rows"] for r in runs),strict=True):
        if any(any(x[k]!=rows[0][k] for k in ("task","generated","choices","drafts","output_sha256",
                    "prompt_misses","decode_misses","windows","paused","copies")) for x in rows[1:]):
            raise ValueError("reference mismatch")
        if any(rows[1][k]!=rows[4][k] for k in ("restored","partial_misses")):
            raise ValueError("cache state changed")
    def metrics(entries):
        rows=[x for r in entries for x in r["rows"]]
        gen=sum(x["generated"] for x in rows)
        sec=sum(x["decode"] for x in rows)
        ttft=sum(x["ttft"] for x in rows)
        repair=sum(x.get("repair",0) for x in rows)
        return dict(decode=(gen-len(rows))/sec,request=gen/(sec+ttft+repair),
                    repair_ms=1000*repair/len(rows),ttft_ms=1000*ttft/len(rows))
    by_run=[metrics([r]) for r in runs]
    dense=metrics(runs[1:3])
    sparse=metrics(runs[::3])
    return dict(binary=runs[0]["binary"],peak_mib=max(r["peak_mib"] for r in runs),
                by_run=by_run,dense=dense,partial=sparse,
                paired_pct={k:[100*(by_run[x][k]/by_run[y][k]-1) for x,y in ((0,1),(3,2))]
                            for k in ("decode","request")})


if __name__=="__main__":
    print(json.dumps(report(*sys.argv[1:]),indent=2,allow_nan=False))
