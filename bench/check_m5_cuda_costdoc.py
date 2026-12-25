"""ABBA cost-weighted retention vs constant credit on fresh pinned prompts."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_warmcli import LAB, launch


def run(owner):
    result = {}
    binary = hashlib.sha256((LAB/"m5_resident_costdoc.exe").read_bytes()).hexdigest()
    manifest = json.loads(Path("bench/m5_stream_costdoc_manifest.json").read_bytes())
    ref = None
    for small in (False,True):
        budget = "16" if small else "full"
        runs = []
        for i,weighted in enumerate((False,True,True,False)):
            path = Path(f"bench/m5_stream_cuda_costdoc{budget}_{i}.json")
            if not path.exists():
                row = launch(owner,"costdoc",small,second=True,onepass=True,keep=True,weighted=weighted)
                row["weighted"] = weighted
                with path.open("x") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                    f.write("\n")
                time.sleep(5)
            row = json.loads(path.read_bytes())
            if (row["arm"]!="costdoc" or row["binary"]!=binary or row["weighted"]!=weighted
                    or row["slots"]!=(2436 if small else 5974)):
                raise ValueError(f"build drift {path}")
            if ref is None:
                ref = row["rows"]
            for x,y,m in zip(row["rows"],ref,manifest,strict=True):
                if (x["task"]!=m["task"] or x["prompt_choices"]!=280*m["length"]
                        or x["windows"]!=[0,x["drafts"],0] or x["copies"] or x["paused"]
                        or any(x[k]!=y[k] for k in ("task","generated","choices","output_sha256","drafts"))):
                    raise ValueError(f"control drift {path} {x['task']}")
            runs.append(row["rows"])
            print(budget,i,weighted,row["peak_mib"],flush=True)
        a,b,c,d = runs
        for label,x,y in (("uniform",a,d),("weighted",b,c)):
            rows = x+y
            def speed(group):
                return sum(r["generated"]-1 for r in group)/sum(r["decode"] for r in group)
            result[f"{budget}_{label}"] = dict(decode_tps=speed(rows),pair_tps=[speed(x),speed(y)],
                decode_misses=sum(r["decode_misses"] for r in rows),
                faster_than_uniform=sum(u["decode"]+v["decode"]<p["decode"]+q["decode"]
                    for u,v,p,q in zip(x,y,a,d,strict=True)),
                total_tps=sum(r["generated"] for r in rows)/sum(r["decode"]+r["ttft"] for r in rows))
    return result


if __name__=="__main__":
    report = run(sys.argv[1])
    print(report)
    with Path("bench/m5_stream_cuda_costdoc.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
