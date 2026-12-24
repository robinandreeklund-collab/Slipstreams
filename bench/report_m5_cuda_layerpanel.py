"""Audit a layer replacement against the same original GPU on each prompt."""
import argparse
import hashlib
import json
from pathlib import Path
from report_m5_cuda_gainpanel import stats
from report_m5_cuda_panel import KEYS,audit,load


def report(protected=False,moment=False):
    protected = protected or moment
    layer = load("cuda_momentpack" if moment else "cuda_layerpack")
    records = layer["experts"]
    if set(map(int,records))!=set(range(512)) or sum(r["bytes"] for r in records.values())!=layer["bytes"]:
        raise ValueError("incomplete layer")
    tag = "momentpanel" if moment else "protectedpanel" if protected else "layerpanel"
    if protected:
        plan = load("cuda_layerprotect")
        rank = sorted(range(512),key=lambda e:-plan["scores"][e])
        if rank[:132]!=plan["keep"] or not plan["passed"]:
            raise ValueError("ranking drift")
        records = {e:v for e,v in records.items() if int(e) not in plan["keep"]}
        size = 132*3203072+64+sum(v["bytes"] for v in records.values())
        if size!=plan["bytes"] or size>.85*layer["row2_bytes"]:
            raise ValueError("protection bytes")
    digest = hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest()
    rows = {}
    counts = [0]*512
    for key in KEYS:
        path = Path(f"bench/m5_stream_cuda_{tag}_{key}.json")
        if not path.exists():
            continue
        old = load("cuda_panel_"+key)
        row = rows[key] = json.loads(path.read_bytes())
        audit(key,row,digest,set(map(int,records)))
        if any(old[k]!=row[k] for k in ("input_sha256","reference_nll","device","route_counts")):
            raise ValueError("baseline changed: "+key)
        counts = [a+b for a,b in zip(counts,row["route_counts"],strict=True)]
    return dict(completed=len(rows),pending=[k for k in KEYS if k not in rows],
                active=sum(x>0 for x in counts),calls=sum(counts),
                compressed_active=sum(counts[int(e)]>0 for e in records),
                compressed_calls=sum(counts[int(e)] for e in records),
                overall=stats(rows),over_kl=[k for k,r in rows.items() if r["kl"]>.01],
                over_ppl=[k for k,r in rows.items() if r["ppl_pct"]>.5])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save",action="store_true")
    parser.add_argument("--protected",action="store_true")
    parser.add_argument("--moment",action="store_true")
    args = parser.parse_args()
    result = report(args.protected,args.moment)
    print(json.dumps(result,indent=2))
    if args.save:
        if result["pending"]:
            parser.error("incomplete panel")
        tag = "moment" if args.moment else "protected" if args.protected else "layer"
        with Path(f"bench/m5_stream_cuda_{tag}_summary.json").open("x") as f:
            json.dump(result,f,indent=2,allow_nan=False)
            f.write("\n")
