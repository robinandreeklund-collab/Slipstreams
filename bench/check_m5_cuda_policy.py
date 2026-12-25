"""Mirrored same-binary MTP crossover, two budgets, no CPU inference."""
from pathlib import Path
import hashlib
import json
import sys
import time
from check_m5_cuda_warmcli import LAB, launch


def run(owner,small=False):
    budget = "16" if small else "full"
    policies = ("fixed","auto","nocopy") if small else ("auto","nocopy","fixed")
    runs = {p:[] for p in policies}
    ref = json.loads(Path(f"bench/m5_stream_cuda_fixdoc{budget}_1.json").read_bytes())["rows"]
    binary = hashlib.sha256((LAB/"m5_resident_policy.exe").read_bytes()).hexdigest()
    for i,policy in enumerate(policies+policies[::-1]):
        path = Path(f"bench/m5_stream_cuda_policy{budget}_{i}.json")
        if not path.exists():
            row = launch(owner,"policy",small,second=True,onepass=True,keep=True,policy=policy)
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            time.sleep(5)
        row = json.loads(path.read_bytes())
        if row["arm"]!=policy or row["binary"]!=binary or row["slots"]!=(2436 if small else 5974):
            raise ValueError(f"build drift {path}")
        for r,b in zip(row["rows"],ref,strict=True):
            fields = ("task","generated","output_sha256","prompt_choices")
            if policy=="fixed":
                fields += ("choices","windows","drafts","misses","decode_misses")
            if any(r[k]!=b[k] for k in fields) or (policy!="auto" and r["copies"]):
                raise ValueError(f"policy drift {path} {r['task']}")
        runs[policy].append(row["rows"])
        print(i,policy,row["peak_mib"],flush=True)
    results = {}
    for key,(a,b) in runs.items():
        rows = a+b
        def speed(group):
            return sum(r["generated"]-1 for r in group)/sum(r["decode"] for r in group)
        results[key] = dict(decode_tps=speed(rows),pairs=[speed(a),speed(b)],
            total_tps=sum(r["generated"] for r in rows)/sum(r["decode"]+r["ttft"] for r in rows),
            windows=list(map(sum,zip(*(r["windows"] for r in rows)))),
            faster_than_auto=sum(x["decode"]+y["decode"]<u["decode"]+v["decode"]
                                  for x,y,u,v in zip(a,b,*runs["auto"],strict=True)),
            counters={k:sum(r[k] for r in rows) for k in ("decode_misses","copies","drafts","paused")})
    return results


if __name__=="__main__":
    report = run(sys.argv[1])
    print(report)
    with Path("bench/m5_stream_cuda_policy.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
