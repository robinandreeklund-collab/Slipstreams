"""CUDA inference, tokenizer-only scoring. Never execute or log completions."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from check_m5_cuda_warmcli import BASE, LAB, launch


def judge(keys,ids):
    code = """
import json,sys
from pathlib import Path
sys.path.insert(0,"bench")
from check_m5_answer import visible,correct
from mistral_common.tokens.tokenizers.tekken import Tekkenizer
tk=Tekkenizer.from_file(Path.home()/".cache/inferensmotor/mistral5-nano-release/tekken.json")
targets=json.loads(Path("bench/m5_stream_transfer_expected.json").read_bytes())
out=[]
for k,t in json.load(sys.stdin):
    ok=False
    eos=t[-1]==2
    if eos:
        try:
            s=tk.decode(visible(t))
            ok=(s.strip()==targets[k]) if k.startswith("transfer_") else correct(k,s)
        except ValueError:
            pass
    out.append(dict(eos=eos,correct=ok))
print(json.dumps(out))
"""
    exe = BASE/"venv-mistral-common/Scripts/python.exe"
    return json.loads(subprocess.check_output([str(exe),"-B","-c",code],text=True,
                       input=json.dumps(list(zip(keys,ids,strict=True))),timeout=60))


def run(owner):
    results = {}
    control = None
    for small in (True,False):
        tag = "func16" if small else "funcfull"
        for arm in (("funcbase","funclinear") if small else ("funclinear","funcbase")):
            path = Path(f"bench/m5_stream_cuda_{tag}_{arm}.json")
            if not path.exists():
                row = launch(owner,arm,small,judge=judge)
                with path.open("x") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                    f.write("\n")
                time.sleep(5)
            row = json.loads(path.read_bytes())
            if row["arm"]!=arm or row["binary"]!=hashlib.sha256((LAB/f"m5_resident_{arm}.exe").read_bytes()).hexdigest():
                raise ValueError("functional build drift")
            rows = row["rows"]
            if control is None:
                control = rows
            changed = [x["task"] for x,y in zip(rows,control,strict=True)
                       if any(x[k]!=y[k] for k in ("task","generated","choices","output_sha256"))]
            failed = [x["task"] for x in rows if not x["correct"] or not x["eos"]]
            results[f"{tag}_{arm}"] = dict(changed=changed,failed=failed,
                 ttft_s=sum(x["ttft"] for x in rows)/len(rows),peak_mib=row["peak_mib"],
                 emissions=sum(x["generated"] for x in rows))
            print(tag,arm,changed,failed,flush=True)
    return results


if __name__=="__main__":
    report = run(sys.argv[1])
    with Path("bench/m5_stream_cuda_functional.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
    if any(v["changed"] or v["failed"] for v in report.values()):
        raise ValueError("functional gate failed")
