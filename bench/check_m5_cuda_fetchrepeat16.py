"""Replicate 64 vs 128 split-refill blocks on two other prompts in reversed order."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_sparsefit16 import EXE,load,report

PANEL=json.loads(Path("bench/m5_stream_sparseedge_manifest.json").read_bytes())


def controls(item):
    n=item["length"]
    baseline=load(f"sparsecli16_{n}_4")
    rows=[load(f"fetchrepeat16_{n}_{b}") for b in (128,64)]
    for blocks,row in zip((128,64),rows,strict=True):
        if (row["blocks"]!=blocks or row["slots"]!=2262 or not 0<row["peak_mib"]<16384
                or row["first64"]!=baseline["output_sha256"] or row["binary"]!=baseline["binary"]
                or row["cap"]!=256 or row["width"]!=4 or any(row[k]!=v for k,v in item.items())
                or any(row[k]!=rows[0][k] for k in ("digest","choices","output_sha256","generated",
                     "rounds","misses","eos","verified_words","split_sites","wide_forks","sparse_groups"))):
            raise ValueError(f"unmatched transfer controls {n} {blocks}")
    return [dict(row,overlap=True) for row in rows]


def schedule():
    for item in PANEL:
        refs=controls(item)
        for k,idx in enumerate((1,0,0,1,0,1,1,0)):
            yield f"fetchrepeattime16_{item['length']}_{k}",item,k,4,refs[idx]


def audit(owner):
    from check_m5_cuda_sparsect import capture
    for item in PANEL:
        n=item["length"]
        for blocks in (64,128):
            path=Path(f"bench/m5_stream_cuda_fetchrepeat16_{n}_{blocks}.json")
            binary=hashlib.sha256(EXE.read_bytes()).hexdigest()
            if binary!=load(f"sparsecli16_{n}_4")["binary"]:
                raise ValueError("binary drift")
            if not path.exists():
                row=capture(owner,item,4,True,exe=EXE,compact=True,overlap=True,
                            cli=True,cap=256,balanced=True,blocks=blocks)
                row["binary"]=binary
                with path.open("x") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                    f.write("\n")
                time.sleep(6)
        a,b=controls(item)
        print(n,"identical grid traces",a["generated"],a["eos"],max(a["peak_mib"],b["peak_mib"]),flush=True)


if __name__=="__main__":
    if len(sys.argv)>1:
        from check_m5_cuda_sparsect import run
        audit(sys.argv[1])
        run(sys.argv[1],exe=EXE,schedule=schedule,compact=True)
    report(schedule,"blocks",(128,64))
