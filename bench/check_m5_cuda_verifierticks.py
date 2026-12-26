"""Profile fork stages on the GPU. Instrumented launches are excluded from E2E."""
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from check_m5_cuda_sparseprobe import capture,LAB,DIR
from report_m5_cuda_sparsect import load

EXE=LAB/"m5_verifierticks.exe"
FIELDS="layers misses setup w1_fetch w2_ready exp1 wait_w2 exp2 post main tail bad".split()


def run(owner,*,balanced=False,grid=False,full=False):
    if full and (not grid or balanced):
        raise ValueError("invalid full profile")
    if grid and not (balanced or full):
        raise ValueError("grid requires 78 slots")
    series="verifierfit" if balanced else "verifierticks"
    binary=hashlib.sha256(EXE.read_bytes()).hexdigest()
    for item in json.loads(Path("bench/m5_stream_sparselong_manifest.json").read_bytes()):
        n=item["length"]
        ref=load(f"sparsedecodefull_{n}_4" if full else f"sparsefit16_{n}" if balanced else f"sparsedecode16_{n}_4")
        for idx in range(4 if grid else 2):
            blocks=(64,128,128,64)[idx] if grid else None
            tag="verifiergridfull" if full else "verifiergrid" if grid else series
            path=Path(f"bench/m5_stream_cuda_{tag}_{n}_{idx}.json")
            if hashlib.sha256(EXE.read_bytes()).hexdigest()!=binary:
                raise ValueError("binary drift")
            if balanced or full:
                old=load(f"verifierticks_{n}_{idx%2}")
                if old["binary"]!=binary or old["slots"]!=1885 or ref["slots"]!=(5974 if full else 2262) or any(
                        old[k]!=ref[k] for k in ("input_sha256","output_sha256","rounds","choices","generated")):
                    raise ValueError("unmatched capacity controls")
            if path.exists():
                row=json.loads(path.read_bytes())
            else:
                row=capture(owner,item,4,False,exe=EXE,compact=not full,overlap=True,cli=True,cap=256,balanced=balanced,blocks=blocks)
                log=(DIR/row["log"]).read_text(errors="replace")
                line,=re.findall(r"m5: verifier ticks ([0-9 ]+)",log)
                row.update(binary=binary,ticks=dict(zip(FIELDS,map(int,line.split()),strict=True)))
            if (row["binary"]!=binary or not 0<row["peak_mib"]<(29000 if full else 16384) or any(row[k]!=ref[k] for k in
                    ("input_sha256","choices","misses","generated","output_sha256","rounds","eos",
                     "verified_words","slots","split_sites","wide_forks","sparse_groups"))):
                raise ValueError("unmatched verifier run")
            v=row["ticks"]
            if grid:
                expected=row if full and idx==0 else load(f"verifiergridfull_{n}_0" if full else f"verifierfit_{n}_0")
            if grid and (row["blocks"]!=blocks or v["misses"]!=expected["ticks"]["misses"]):
                raise ValueError("unmatched grid profile")
            if v["bad"] or v["layers"]!=28*row["rounds"] or not 0<v["misses"]<=row["misses"]:
                raise ValueError(v)
            print(n,idx,v["layers"],v["misses"],
                  {k:round(v[k]/row["rounds"]/1e6,3) for k in FIELDS[2:-1]},flush=True)
            if not path.exists():
                with path.open("x") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                    f.write("\n")
                time.sleep(6)


if __name__=="__main__":
    run(sys.argv[1])
