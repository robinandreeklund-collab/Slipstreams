"""Profile fork overlap on the combined CLI against uninstrumented fixed controls."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_warmcli import LAB, launch


def counters(log):
    fields = "layers fetch late exposed bad serial_layers serial_fetch shared overlap tail routed_last".split()
    records = []
    for line in (LAB/"mtptraces"/log).read_text(errors="replace").splitlines():
        if line.startswith("pilot_fork "):
            records.append(dict(zip(fields,map(int,line.split()[1:]),strict=True),widths={}))
        elif line.startswith("pilot_width "):
            width,*values = map(int,line.split()[1:])
            records[-1]["widths"][str(width)] = dict(zip(("layers","misses","exposed","fetch"),values,strict=True))
    for ft in records:
        widths = ft["widths"]
        if (not ft["layers"] or ft["bad"] or ft["exposed"]>min(ft["fetch"],ft["late"])
                or ft["overlap"]>min(ft["shared"],ft["fetch"]) or set(widths)!={"2"}
                or any(widths["2"][k]!=ft[k] for k in ("layers","fetch","exposed"))):
            raise ValueError(f"invalid timestamps {log}")
        ft["side_misses"] = widths["2"]["misses"]
    return records


def run(owner,buckets=None):
    prefix = "binsdoc" if buckets else "forkdoc"
    results = {}
    for small,combo in ((False,False),(False,True),(True,True),(True,False)):
        budget = "16" if small else "full"
        arm = prefix+("combo" if combo else "base")
        ref = json.loads(Path(f"bench/m5_stream_cuda_fixdoc{budget}_{int(combo)}.json").read_bytes())
        key = budget+("_combo" if combo else "_base")
        path = Path(f"bench/m5_stream_cuda_{prefix}{key}.json")
        if not path.exists():
            row = launch(owner,arm,small,second=True,keep=combo,onepass=combo)
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            time.sleep(5)
        row = json.loads(path.read_bytes())
        if row["arm"]!=arm or row["binary"]!=hashlib.sha256((LAB/f"m5_resident_{arm}.exe").read_bytes()).hexdigest():
            raise ValueError("profile build drift")
        times = counters(row["log"])
        for x,y,t in zip(row["rows"],ref["rows"],times,strict=True):
            if (any(x[k]!=y[k] for k in ("task","generated","choices","output_sha256","misses","windows","drafts"))
                    or t["side_misses"]>x["misses"]):
                raise ValueError(f"profile drift {key} {x['task']}")
        tokens = sum(r["generated"]-1 for r in row["rows"])
        sums = {k:sum(t[k] for t in times) for k in times[0] if k!="widths"}
        results[key] = dict(totals=sums,decode_tokens=tokens,
            exposed_ms_per_token=sums["exposed"]/tokens/1e6,
            overlap_fraction=sums["overlap"]/sums["fetch"])
        if buckets:
            results[key]["breakdown"] = buckets(row,times)
        print(key,results[key]["exposed_ms_per_token"],flush=True)
    return results


if __name__=="__main__":
    report = run(sys.argv[1])
    with Path("bench/m5_stream_cuda_forkdoc.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
