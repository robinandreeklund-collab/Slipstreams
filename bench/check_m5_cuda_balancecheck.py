"""Score 78 slots first. Then mirror the document crossover on independent prompts."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_halfdocs import verify
from check_m5_cuda_warmcli import LAB, launch
from check_m5_cuda_prefside import parse
from check_m5_cuda_functional import judge


def run(owner):
    controls={}
    logs=set()
    for i,balanced in enumerate((True,True,False,False,True)):
        scored=i==0
        ref=json.loads(Path(f"bench/m5_stream_cuda_halvescompact_{1 if scored else 3}.json").read_bytes())
        binary=ref["binary"]
        if hashlib.sha256((LAB/"m5_resident_halves.exe").read_bytes()).hexdigest()!=binary:
            raise ValueError("changed executable")
        path=Path(f"bench/m5_stream_cuda_balancecheck_{i}.json")
        if path.exists():
            row=json.loads(path.read_bytes())
        else:
            samples=[]
            row=launch(owner,"halves",True,second=not scored,onepass=True,keep=True,
                       pre_side=True,judge=judge if scored else None,compact=True,
                       telemetry=samples,halves=True,balanced=balanced)
            parse(row,True,False)
            row.update(halves=True,telemetry=samples,telemetry_fields=ref["telemetry_fields"])
        control=controls.setdefault(scored,row) if balanced else ref
        verify(row,ref,control,binary,True,True,balanced=balanced,panel="halves",scored=scored)
        if row["log"] in logs or row["log"]==ref["log"]:
            raise ValueError("repeated launch")
        logs.add(row["log"])
        print(i,row["slots"],row["peak_mib"],len(row["rows"]),flush=True)
        if not path.exists():
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            time.sleep(6)


if __name__=="__main__":
    run(sys.argv[1])
