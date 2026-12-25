"""Validate per-request histogram conservation and aggregate CUDA timestamps."""
from pathlib import Path
import json
import sys
from check_m5_cuda_forkdoc import run, LAB


def buckets(row,times,panel="docs"):
    log = (LAB/"mtptraces"/row["log"]).read_text(errors="replace")
    records = [list(map(int,l.split()[1:])) for l in log.splitlines() if l.startswith("pilot_bucket ")]
    if len(records)!=49*len(times):
        raise ValueError("incomplete buckets")
    fields = ("layers","misses","exposed","fetch")
    total = [dict.fromkeys(fields,0) for _ in range(49)]
    for i,ft in enumerate(times):
        group = records[49*i:49*(i+1)]
        for j,(index,*values) in enumerate(group):
            if (j!=index or values[2]>values[3] or (j<28 and values[0]*28!=ft["layers"])
                    or (j>=28 and values[1]!=(j-28)*values[0])):
                raise ValueError(f"bad bucket {i} {j}")
            for k,v in zip(fields,values,strict=True):
                total[j][k]+=v
        for part in (group[:28],group[28:]):
            if any(sum(r[j+1] for r in part)!=ft["widths"]["2"][k] for j,k in enumerate(fields)):
                raise ValueError("width conservation failed")
    manifest = json.loads(Path(f"bench/m5_stream_{panel}_manifest.json").read_bytes())
    split = dict(prompt=0,trunk=0,draft=0)
    for r,m,ft in zip(row["rows"],manifest,times,strict=True):
        draft = r["decode_misses"]-ft["side_misses"]
        if (r["prompt_choices"]!=m["length"]*280 or r["task"]!=m["task"]
                or ft["layers"]!=28*r["drafts"] or not 0<=draft<=10*r["drafts"]
                or r["choices"]!=r["prompt_choices"]+r["drafts"]*570):
            raise ValueError(f"unmatched expert counts {r['task']}")
        split["prompt"]+=r["prompt_misses"]
        split["trunk"]+=ft["side_misses"]
        split["draft"]+=draft
    if sum(split.values())!=sum(r["misses"] for r in row["rows"]):
        raise ValueError("total fetch conservation failed")
    return dict(by_layer=total[:28],by_misses=total[28:],fetches=split)


if __name__=="__main__":
    report = run(sys.argv[1],buckets)
    with Path("bench/m5_stream_cuda_binsdoc.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
