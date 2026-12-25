"""Same resident binary and exact schedule. Vary only side-stream fetch grid."""
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_warmcli import launch


def run(owner):
    results = {}
    for small in (True,False):
        tag = "resident16" if small else "residentfull"
        prior = json.loads(Path(f"bench/m5_stream_cuda_{tag}_1.json").read_bytes())
        runs = []
        for i,blocks in enumerate((128,64,64,128)):
            path = Path(f"bench/m5_stream_cuda_fetchgrid_{tag}_{i}.json")
            if not path.exists():
                row = launch(owner,"credit",small,blocks)
                with path.open("x") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                    f.write("\n")
                time.sleep(5)
            row = json.loads(path.read_bytes())
            if (row["blocks"]!=blocks or row["binary"]!=prior["binary"] or
                    any(x[k]!=y[k] for x,y in zip(row["rows"],prior["rows"],strict=True)
                        for k in ("task","generated","choices","misses","output_sha256"))):
                raise ValueError(f"unmatched CLI {path}")
            runs.append(row)
            print(tag,i,blocks,sum(r["decode"] for r in row["rows"]),flush=True)
        for blocks in (128,64):
            data = [r for q in runs if q["blocks"]==blocks for r in q["rows"]]
            decode = sum(r["decode"] for r in data)
            ttft = sum(r["ttft"] for r in data)
            emitted = sum(r["generated"] for r in data)
            results[f"{tag}_{blocks}"] = dict(ttft_s=ttft/len(data),
                decode_tps=(emitted-len(data))/decode,request_tps=emitted/(ttft+decode))
    return results


if __name__=="__main__":
    report = run(sys.argv[1])
    print(report)
    with Path("bench/m5_stream_cuda_fetchgrid.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
