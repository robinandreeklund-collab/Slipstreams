"""Compare split refill launch grids with frozen routes at 2262 slots."""
import sys
import json
import time
import hashlib
from pathlib import Path
from check_m5_cuda_sparsefit16 import PANEL,EXE,load,report


def controls(item):
    n=item["length"]
    original=load(f"sparsefit16_{n}")
    trial=load(f"sparsefetch16_{n}")
    if (trial["blocks"]!=64 or not 0<trial["peak_mib"]<16384 or original["slots"]!=2262
            or any(trial[k]!=original[k] for k in ("input_sha256","binary","digest","choices",
                "output_sha256","generated","rounds","misses","slots","cap","eos","verified_words"))):
        raise ValueError("unmatched grids")
    return dict(original,overlap=True,blocks=128),dict(trial,overlap=True)


def schedule():
    for item in PANEL:
        refs=controls(item)
        for k,idx in enumerate((0,1,1,0,1,0,0,1)):
            yield f"sparsefetchtime16_{item['length']}_{k}",item,k,4,refs[idx]


if __name__=="__main__":
    if len(sys.argv)>1:
        from check_m5_cuda_sparsect import run,capture
        for item in PANEL:
            n=item["length"]
            path=Path(f"bench/m5_stream_cuda_sparsefetch16_{n}.json")
            binary=hashlib.sha256(EXE.read_bytes()).hexdigest()
            if binary!=load(f"sparsefit16_{n}")["binary"]:
                raise ValueError("binary drift")
            if not path.exists():
                row=capture(sys.argv[1],item,4,True,exe=EXE,compact=True,overlap=True,
                            cli=True,cap=256,balanced=True,blocks=64)
                row["binary"]=binary
                with path.open("x") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                    f.write("\n")
                time.sleep(6)
            print(n,"matched grid audit",controls(item)[1]["peak_mib"],flush=True)
        run(sys.argv[1],exe=EXE,schedule=schedule,compact=True)
    report(schedule,"blocks",(128,64))
