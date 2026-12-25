"""Score through EOS then compare the second pinned source panel in reverse order."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_functional import judge
from check_m5_cuda_prefside import parse
from check_m5_cuda_warmcli import LAB,launch


def run(owner,small):
    budget="16" if small else "full"
    binary=hashlib.sha256((LAB/"m5_resident_prefcheck.exe").read_bytes()).hexdigest()
    prior=json.loads(Path(f"bench/m5_stream_cuda_costdoc{budget}_0.json").read_bytes())
    control=json.loads(Path("bench/m5_stream_cuda_func16_funcbase.json").read_bytes())
    baseline=None
    for i,side in enumerate((False,True,True,False,False,True)):
        scored=i<2
        path=Path(f"bench/m5_stream_cuda_prefcheck{budget}_{i}.json")
        if path.exists():
            row=json.loads(path.read_bytes())
        else:
            row=launch(owner,"prefcheck",small,second=not scored,onepass=True,keep=True,
                       pre_side=side,judge=judge if scored else None)
            parse(row,side,False)
        if (row["arm"]!="prefcheck" or row["binary"]!=binary or row["side"]!=side or
                row["profile"] or row["slots"]!=prior["slots"] or not sum(m[3] for m in row["coverage"])):
            raise ValueError("build or coverage drift")
        if i==0:
            baseline=row
        ref=baseline if scored else prior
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
