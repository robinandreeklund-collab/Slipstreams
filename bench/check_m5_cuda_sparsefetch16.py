"""Compare split refill launch grids with frozen routes at compact or full budget."""
import sys
import json
import time
import hashlib
from pathlib import Path
from check_m5_cuda_sparsefit16 import PANEL,EXE,load,report


def reference(n,full,small=False):
    if small:
        if full:
            raise ValueError("conflicting budgets")
        return load(f"sparsedecode16_{n}_4")
    return load(f"sparsedecodefull_{n}_4" if full else f"sparsefit16_{n}")


def controls(item,full=False,small=False):
    budget="small" if small else "full" if full else "16"
    n=item["length"]
    original=reference(n,full,small)
    trial=load(f"sparsefetch{budget}_{n}")
    if (trial["blocks"]!=64 or not 0<trial["peak_mib"]<(29000 if full else 16384) or original["slots"]!=(1885 if small else 5974 if full else 2262)
            or any(trial[k]!=original[k] for k in ("input_sha256","binary","digest","choices",
                "output_sha256","generated","rounds","misses","slots","cap","eos","verified_words"))):
        raise ValueError("unmatched grids")
    return dict(original,overlap=True,blocks=128),dict(trial,overlap=True)


def schedule(full=False,small=False):
    budget="small" if small else "full" if full else "16"
    for item in PANEL:
        refs=controls(item,full,small)
        for k,idx in enumerate((0,1,1,0,1,0,0,1)):
            yield f"sparsefetchtime{budget}_{item['length']}_{k}",item,k,4,refs[idx]


def main(full=False,small=False):
    from functools import partial
    budget="small" if small else "full" if full else "16"
    trials=partial(schedule,full=full,small=small)
    if len(sys.argv)>1:
        from check_m5_cuda_sparsect import run,capture
        for item in PANEL:
            n=item["length"]
            path=Path(f"bench/m5_stream_cuda_sparsefetch{budget}_{n}.json")
            binary=hashlib.sha256(EXE.read_bytes()).hexdigest()
            if binary!=reference(n,full,small)["binary"]:
                raise ValueError("binary drift")
            if not path.exists():
                row=capture(sys.argv[1],item,4,True,exe=EXE,compact=not full,overlap=True,
                            cli=True,cap=256,balanced=not (full or small),blocks=64)
                row["binary"]=binary
                with path.open("x") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                    f.write("\n")
                time.sleep(6)
            print(n,"matched grid audit",controls(item,full,small)[1]["peak_mib"],flush=True)
        run(sys.argv[1],exe=EXE,schedule=trials,compact=not full)
    report(trials,"blocks",(128,64))


if __name__=="__main__":
    main()
