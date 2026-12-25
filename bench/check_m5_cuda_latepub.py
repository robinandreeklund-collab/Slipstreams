"""ABBA delayed publication vs fixed MTP combo. Demand exact traffic parity."""
from pathlib import Path
import hashlib
import json
import sys
import time
from check_m5_cuda_warmcli import LAB, launch


def run(owner):
    result = {}
    for small in (False,True):
        budget = "16" if small else "full"
        prior = json.loads(Path(f"bench/m5_stream_cuda_fixdoc{budget}_1.json").read_bytes())
        runs = []
        for i,arm in enumerate(("fixdoccombo","latepub","latepub","fixdoccombo")):
            path = Path(f"bench/m5_stream_cuda_latepub{budget}_{i}.json")
            if not path.exists():
                row = launch(owner,arm,small,second=True,onepass=True,keep=True)
                with path.open("x") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                    f.write("\n")
                time.sleep(5)
            row = json.loads(path.read_bytes())
            if (row["arm"]!=arm or row["binary"]!=hashlib.sha256((LAB/f"m5_resident_{arm}.exe").read_bytes()).hexdigest()
                    or row["slots"]!=prior["slots"] or (arm=="fixdoccombo" and row["binary"]!=prior["binary"])):
                raise ValueError(f"build drift {path}")
            for r,b in zip(row["rows"],prior["rows"],strict=True):
                if {k:v for k,v in r.items() if k not in ("ttft","decode")}!={k:v for k,v in b.items() if k not in ("ttft","decode")}:
                    raise ValueError(f"output, window or placement drift {path} {r['task']}")
            runs.append(row["rows"])
            print(budget,i,arm,row["peak_mib"],flush=True)
        a,b,c,d = runs
        def speed(rows):
            return sum(r["generated"]-1 for r in rows)/sum(r["decode"] for r in rows)
        for label,x,y in (("original",a,d),("latepub",b,c)):
            rows = x+y
            result[budget+"_"+label] = dict(decode_tps=speed(rows),pair_tps=[speed(x),speed(y)],
                ttft_s=sum(r["ttft"] for r in rows)/len(rows),
                total_tps=sum(r["generated"] for r in rows)/sum(r["ttft"]+r["decode"] for r in rows))
    return result


if __name__=="__main__":
    report = run(sys.argv[1])
    print(report)
    with Path("bench/m5_stream_cuda_latepub.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
