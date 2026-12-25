"""Score through EOS then compare the second pinned source panel in reverse order."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_functional import judge
from check_m5_cuda_prefside import parse
from check_m5_cuda_warmcli import LAB,launch


def run(owner,small,compact=False,repeat=False):
    budget="16" if small else "full"
    binary=hashlib.sha256((LAB/"m5_resident_prefcheck.exe").read_bytes()).hexdigest()
    prior=json.loads(Path(f"bench/m5_stream_cuda_costdoc{budget}_0.json").read_bytes())
    control=json.loads(Path("bench/m5_stream_cuda_func16_funcbase.json").read_bytes())
    if compact:
        budget="compact"
    elif repeat:
        budget="repeat"
    baseline=None
    compact_ref=None
    order=(False,True,False,True,True,False) if repeat else (False,True,True,False,False,True)
    for i,side in enumerate(order):
        scored=i<2
        path=Path(f"bench/m5_stream_cuda_prefcheck{budget}_{i}.json")
        if path.exists():
            row=json.loads(path.read_bytes())
        else:
            telemetry=[] if compact or repeat else None
            row=launch(owner,"prefcheck",small,second=not scored,onepass=True,keep=True,
                       pre_side=side,judge=judge if scored else None,compact=compact,telemetry=telemetry)
            parse(row,side,False)
            if telemetry is not None:
                if not telemetry or max(x[1] for x in telemetry)>row["peak_mib"]:
                    raise ValueError("invalid telemetry")
                row["telemetry_fields"]="seconds mib sm_mhz mem_mhz temp_c power_w util_pct pcie_gen pcie_width".split()
                row["telemetry"]=telemetry
        if (row["arm"]!="prefcheck" or row["binary"]!=binary or row["side"]!=side or
                row["profile"] or row["slots"]!=(1885 if compact else prior["slots"]) or not sum(m[3] for m in row["coverage"])):
            raise ValueError("build or coverage drift")
        if i==0:
            baseline=row
        if compact and i==2:
            for x,y in zip(row["rows"],prior["rows"],strict=True):
                if any(x[k]!=y[k] for k in ("task","generated","choices","drafts","output_sha256",
                        "prompt_choices","windows","paused","copies")):
                    raise ValueError("compact output mismatch")
            compact_ref=row
        ref=baseline if scored else (compact_ref if compact else prior)
        for x,y in zip(row["rows"],ref["rows"],strict=True):
            if any(x[k]!=y[k] for k in ("task","generated","choices","drafts","output_sha256",
                    "prompt_choices","prompt_misses","decode_misses","windows","paused","copies")):
                raise ValueError(f"reference mismatch {path} {x['task']}")
        if scored:
            for x,y in zip(row["rows"],control["rows"],strict=True):
                if not x["correct"] or not x["eos"] or any(x[k]!=y[k] for k in ("task","generated","output_sha256")):
                    raise ValueError(f"answer failed {x['task']}")
        print(budget,i,side,scored,row["peak_mib"],flush=True)
        if not path.exists():
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            time.sleep(5)


if __name__=="__main__":
    for small in (False,True):
        run(sys.argv[1],small)
