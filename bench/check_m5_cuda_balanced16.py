"""ABBA, changing only the cache budget within a hard 16 GiB whole-card cap."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_halfdocs import verify
from check_m5_cuda_warmcli import LAB, launch
from check_m5_cuda_prefside import parse


def run(owner):
    ref=json.loads(Path("bench/m5_stream_cuda_halfdocscompact_0.json").read_bytes())
    binary=ref["binary"]
    controls={False:ref}
    logs=set()
    for i,balanced in enumerate((False,True,True,False)):
        if hashlib.sha256((LAB/"m5_resident_halfdocs.exe").read_bytes()).hexdigest()!=binary:
            raise ValueError("changed document executable")
        path=Path(f"bench/m5_stream_cuda_balanced16_{i}.json")
        if path.exists():
            row=json.loads(path.read_bytes())
        else:
            samples=[]
            row=launch(owner,"halfdocs",True,second=True,onepass=True,keep=True,pre_side=True,
                       compact=True,telemetry=samples,halves=True,balanced=balanced)
            parse(row,True,False)
            row.update(halves=True,telemetry=samples,telemetry_fields=ref["telemetry_fields"])
        verify(row,ref,controls.setdefault(balanced,row),binary,True,True,balanced=balanced)
        if row["log"] in logs or row["log"]==ref["log"]:
            raise ValueError("repeated launch")
        logs.add(row["log"])
        print(i,row["slots"],row["peak_mib"],flush=True)
        if not path.exists():
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            time.sleep(6)


if __name__=="__main__":
    run(sys.argv[1])
