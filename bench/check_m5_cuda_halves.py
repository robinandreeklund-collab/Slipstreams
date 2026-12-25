"""ABBA, fixed MTP. Only vary overlap of W1 products and W2 fetch."""
import hashlib
import json
from pathlib import Path
import sys
import time

from check_m5_cuda_functional import judge
from check_m5_cuda_prefside import parse
from check_m5_cuda_warmcli import LAB, launch


def run(owner, compact):
    budget="compact" if compact else "full"
    binary=hashlib.sha256((LAB/"m5_resident_halves.exe").read_bytes()).hexdigest()
    for i,enabled in enumerate((False,True,False,True,True,False)):
        scored=i<2
        ref=json.loads(Path(f"bench/m5_stream_cuda_prefcheck{budget}_{1 if scored else 2}.json").read_bytes())
        path=Path(f"bench/m5_stream_cuda_halves{budget}_{i}.json")
        if path.exists():
            row=json.loads(path.read_bytes())
        else:
            samples=[]
            row=launch(owner,"halves",compact,second=not scored,onepass=True,keep=True,
                       pre_side=True,judge=judge if scored else None,compact=compact,
                       telemetry=samples,halves=enabled)
            parse(row,True,False)
            row.update(halves=enabled,telemetry=samples,
                       telemetry_fields="seconds mib sm_mhz mem_mhz temp_c power_w util_pct pcie_gen pcie_width".split())
        if (row["arm"]!="halves" or row["binary"]!=binary or row["slots"]!=ref["slots"]
                or not row["side"] or row["profile"] or row["halves"]!=enabled
                or not row["telemetry"] or row["coverage"]!=ref["coverage"]):
            raise ValueError(f"configuration drift {path}")
        for x,y in zip(row["rows"],ref["rows"],strict=True):
            if any(x[k]!=y[k] for k in ("task","generated","choices","drafts","output_sha256",
                    "prompt_choices","prompt_misses","decode_misses","windows","paused","copies")):
                raise ValueError(f"unmatched task {x['task']} in {path}")
            if scored and not (x["correct"] and x["eos"]):
                raise ValueError(f"failed answer {path}")
        print(budget,i,enabled,row["peak_mib"],flush=True)
        if not path.exists():
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            time.sleep(6)


if __name__=="__main__":
    run(sys.argv[1],False)
