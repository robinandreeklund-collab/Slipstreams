"""Single-request CLI parity for cache-only changes, without serving."""
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_mtptrace import capture, KEYS


def run(owner):
    cases = {}
    for i,key in enumerate(KEYS):
        for arm in (("fixedbase","fixedcredit") if i%2==0 else ("fixedcredit","fixedbase")):
            capture(key,owner,arm)
            time.sleep(5)
        pair = [json.loads(Path(f"bench/m5_stream_cuda_{arm}_{key}.json").read_bytes())
                for arm in ("fixedbase","fixedcredit")]
        for field in ("input_sha256","output_sha256","routes","generated","entries","choices"):
            if pair[0][field]!=pair[1][field]:
                raise ValueError(f"{key} mismatch: {field}")
        cases[key] = dict(generated=pair[0]["generated"],misses=[r["misses"] for r in pair],
                          choices=pair[0]["choices"],routes=pair[0]["routes"])
        print("matched",key,cases[key]["misses"],flush=True)
    return dict(spec_fixed=1,slots=4031,cases=cases)


if __name__=="__main__":
    result = run(sys.argv[1])
    with Path("bench/m5_stream_cuda_fixedpair.json").open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
