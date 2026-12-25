"""Mirrored grid sweep. Demand exact placement and fixed verifier decisions."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_warmcli import LAB, launch


def stable(row):
    return {k:v for k,v in row.items() if k not in ("ttft","decode")}


def run(owner,vector=False):
    arm = "load4" if vector else "gridoc"
    binary = hashlib.sha256((LAB/f"m5_resident_{arm}.exe").read_bytes()).hexdigest()
    result = {}
    for small in (True,False):
        budget = "16" if small else "full"
        prior = json.loads(Path(f"bench/m5_stream_cuda_fixdoc{budget}_1.json").read_bytes())
        order = (128,64,32) if small else (32,128,64)
        if vector:
            order = (32,16,"16x4") if small else ("16x4",32,16)
        runs = {b:[] for b in order}
        for i,case in enumerate(order+order[::-1]):
            blocks = 16 if case=="16x4" else case
            path = Path(f"bench/m5_stream_cuda_{arm}{budget}_{i}.json")
            if not path.exists():
                row = launch(owner,arm,small,blocks,second=True,onepass=True,keep=True,load4=case=="16x4")
                if vector:
                    row["vector"] = case=="16x4"
                with path.open("x") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                    f.write("\n")
                time.sleep(5)
            row = json.loads(path.read_bytes())
            if (row["arm"]!=arm or row.get("vector",False)!=(case=="16x4") or row["binary"]!=binary or row["blocks"]!=blocks
                    or row["slots"]!=prior["slots"] or any(stable(r)!=stable(b)
                        for r,b in zip(row["rows"],prior["rows"],strict=True))):
                raise ValueError(f"unmatched run {path}")
            runs[case].append(row["rows"])
            print(budget,i,case,row["peak_mib"],flush=True)
        for blocks,(a,b) in runs.items():
            rows = a+b
            def speed(group):
                return sum(r["generated"]-1 for r in group)/sum(r["decode"] for r in group)
            result[f"{budget}_{blocks}"] = dict(decode_tps=speed(rows),pair_tps=[speed(a),speed(b)],
                **{("faster_than_32" if vector else "faster_than_128"):sum(x["decode"]+y["decode"]<u["decode"]+v["decode"]
                    for x,y,u,v in zip(a,b,*runs[32 if vector else 128],strict=True))},
                total_tps=sum(r["generated"] for r in rows)/sum(r["ttft"]+r["decode"] for r in rows))
    return result


if __name__=="__main__":
    report = run(sys.argv[1])
    print(report)
    with Path("bench/m5_stream_cuda_gridoc.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
