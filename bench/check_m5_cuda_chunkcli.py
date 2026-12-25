"""ABBA, balanced vs default chunks, same generated binary and fixed MTP."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_warmcli import LAB, launch


def run(owner,arm="chunk"):
    if arm not in ("chunk","maxchunk"):
        raise ValueError(arm)
    results = {}
    reference = None
    if arm=="maxchunk":
        reference = json.loads(Path("bench/m5_stream_cuda_chunk16_0.json").read_bytes())["rows"][:8]*2
    for small in (True,False):
        tag = arm+("16" if small else "full")
        runs = []
        for i,enabled in enumerate((False,True,True,False)):
            path = Path(f"bench/m5_stream_cuda_{tag}_{i}.json")
            if not path.exists():
                row = launch(owner,arm,small,second=True,onepass=enabled)
                row["enabled"] = enabled
                with path.open("x") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                    f.write("\n")
                time.sleep(5)
            row = json.loads(path.read_bytes())
            if reference is None:
                reference = row["rows"][:8]*2
            if (row["enabled"]!=enabled or row["binary"]!=hashlib.sha256((LAB/f"m5_resident_{arm}.exe").read_bytes()).hexdigest()
                    or any(x[k]!=y[k] for x,y in zip(row["rows"],reference,strict=True)
                           for k in ("task","generated","choices","output_sha256"))):
                raise ValueError(f"control drift: {path}")
            print(tag,i,enabled,row["peak_mib"],flush=True)
            runs.append(row)
        for enabled in (False,True):
            rows = [r for q in runs if q["enabled"]==enabled for r in q["rows"]]
            decode = sum(r["decode"] for r in rows)
            ttft = sum(r["ttft"] for r in rows)
            emitted = sum(r["generated"] for r in rows)
            results[f"{tag}_{enabled}"] = dict(ttft_s=ttft/len(rows),misses=sum(r["misses"] for r in rows),
                decode_tps=(emitted-len(rows))/decode,request_tps=emitted/(ttft+decode))
    return results


if __name__=="__main__":
    report = run(sys.argv[1])
    print(report)
    with Path("bench/m5_stream_cuda_chunkcli.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
