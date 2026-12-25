"""Verify adaptive MTP through EOS against fixed MTP and task-level checks."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_warmcli import LAB, launch
from check_m5_cuda_functional import judge


def run(owner):
    results = {}
    control = json.loads(Path("bench/m5_stream_cuda_func16_funcbase.json").read_bytes())["rows"]
    for small in (True,False):
        tag = "eos16" if small else "eosfull"
        for arm in (("eosbase","eoscombo") if small else ("eoscombo","eosbase")):
            path = Path(f"bench/m5_stream_cuda_{tag}_{arm}.json")
            if not path.exists():
                enabled = arm=="eoscombo"
                row = launch(owner,arm,small,judge=judge,onepass=enabled,keep=enabled)
                with path.open("x") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                    f.write("\n")
                time.sleep(5)
            row = json.loads(path.read_bytes())
            if row["arm"]!=arm or row["binary"]!=hashlib.sha256((LAB/f"m5_resident_{arm}.exe").read_bytes()).hexdigest():
                raise ValueError("functional build drift")
            rows = row["rows"]
            changed = [x["task"] for x,y in zip(rows,control,strict=True)
                       if any(x[k]!=y[k] for k in ("task","generated","output_sha256"))]
            failed = [x["task"] for x in rows if not x["correct"] or not x["eos"]]
            results[f"{tag}_{arm}"] = dict(changed=changed,failed=failed,
                 ttft_s=sum(x["ttft"] for x in rows)/len(rows),peak_mib=row["peak_mib"],
                 emissions=sum(x["generated"] for x in rows))
            print(tag,arm,changed,failed,flush=True)
    return results


if __name__=="__main__":
    report = run(sys.argv[1])
    with Path("bench/m5_stream_cuda_eoscombo.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
    if any(v["changed"] or v["failed"] for v in report.values()):
        raise ValueError("functional gate failed")
