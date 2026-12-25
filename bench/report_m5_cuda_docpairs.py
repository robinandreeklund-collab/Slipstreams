"""Audit saved CUDA measurements, keeping variation across ABBA pairs visible."""
import argparse
import json
from pathlib import Path
from statistics import median


def load(name):
    return json.loads(Path(f"bench/m5_stream_{name}.json").read_bytes())


def metrics(rows):
    n = len(rows)
    generated = sum(r["generated"] for r in rows)
    first = sum(r["ttft"] for r in rows)
    decode = sum(r["decode"] for r in rows)
    return dict(first_ms=1000*first/n, decode_tps=(generated-n)/decode,
                total_tps=generated/(first+decode), misses=sum(r["misses"] for r in rows))


def delta(a,b):
    return {k:round(100*(b[k]/v-1),3) for k,v in a.items()}


def report(name):
    manifest = load("docs_manifest")
    if len(manifest)!=16 or len({r["sha256"] for r in manifest})!=16:
        raise ValueError("invalid input manifest")
    ref = load(f"cuda_{name}16_0")["rows"]
    result = {}
    for budget in ("16","full"):
        runs = [load(f"cuda_{name}{budget}_{i}") for i in range(4)]
        for trial,run in enumerate(runs):
            enabled = trial in (1,2)
            if name in ("doccombo","fixdoc"):
                prefix = "fixdoc" if name=="fixdoc" else "doc"
                if run["arm"]!=prefix+("combo" if enabled else "base"):
                    raise ValueError("unexpected binary")
            elif run["arm"]!=name or run["enabled"]!=enabled:
                raise ValueError("unexpected order")
            if run["slots"]!=(2436 if budget=="16" else 5974) or not 0<run["peak_mib"]<(16384 if budget=="16" else 29000):
                raise ValueError("unexpected GPU budget")
            for m,r,b in zip(manifest,run["rows"],ref,strict=True):
                if m["task"]!=r["task"] or any(r[k]!=b[k] for k in ("task","generated","output_sha256")):
                    raise ValueError("unmatched output")
                if name=="dockeep" or run["arm"] in ("doccombo","fixdoccombo"):
                    if (r["prompt_choices"]!=280*m["length"] or
                            r["prompt_misses"]+r["decode_misses"]!=r["misses"]):
                        raise ValueError("invalid split counters")
        if any(len({q["binary"] for q in runs if q["arm"]==arm})!=1 for arm in {q["arm"] for q in runs}):
            raise ValueError("binary drift")
        a,b,c,d = [q["rows"] for q in runs]
        per_task = [delta(metrics([x,w]),metrics([y,z])) for x,y,z,w in zip(a,b,c,d,strict=True)]
        result[budget] = dict(
            combined_pct=delta(metrics(a+d),metrics(b+c)),
            first_pair_pct=delta(metrics(a),metrics(b)),
            reversed_pair_pct=delta(metrics(d),metrics(c)),
            median_task_pct={k:median(r[k] for r in per_task) for k in per_task[0]},
            faster_total=sum(r["total_tps"]>0 for r in per_task),
            faster_decode=sum(r["decode_tps"]>0 for r in per_task),
            cap_hits=sum(r["generated"]==(256 if name in ("doccombo","fixdoc") else 96) for r in ref))
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name",choices=("docs","dockeep","doctail","doccombo","fixdoc"))
    name = parser.parse_args().name
    data = json.dumps(report(name),indent=2,allow_nan=False)+"\n"
    path = Path(f"bench/m5_stream_cuda_{name}_pairs.json")
    if path.exists() and path.read_text()!=data:
        raise ValueError("report drift")
    if not path.exists():
        path.write_text(data)
    print(data)
