"""Compare one and three MTP drafts, holding sparse prompt and cache constant."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from check_m5_cuda_sparsefit16 import PANEL,load,report

EXE=Path(".stream-lab/m5_sparsemtp.exe")


def controls(item):
    n=item["length"]
    original=load(f"sparsedecode16_{n}_4")
    rows=[load(f"sparsemtp16_{n}_{d}") for d in (1,3)]
    for d,r in zip((1,3),rows,strict=True):
        if (r["depth"]!=d or r["binary"]!=rows[0]["binary"] or not 0<r["peak_mib"]<16384
                or any(r[k]!=original[k] for k in ("input_sha256","output_sha256","first64",
                    "cap","generated","eos","slots","width","wide_forks","sparse_groups"))):
            raise ValueError(f"unmatched MTP output {n} depth {d}")
    if any(rows[0][k]!=original[k] for k in ("digest","choices","rounds","misses","verified_words")):
        raise ValueError("fixed-one control drift")
    return [dict(r,overlap=True) for r in rows]


def compare(owner,n):
    import torch
    from check_m5_cuda_sparserebatch import gpu,source
    gpu.owner=owner
    gpu.guard(owner,True)
    torch.cuda.set_per_process_memory_fraction(.06)
    with torch.inference_mode(),torch.device("cuda"):
        a,b=controls({"length":n})
        prompts=[]
        for r in (a,b):
            gpu.check()
            _,_,_,layers,seq=source(r)
            if int((layers!=28).sum())!=28*r["rounds"]:
                raise ValueError("unexpected verifier visit count")
            prompts.append(seq)
        if not torch.equal(*prompts):
            raise ValueError("prompt routing drift")
    print(n,"identical prompt routes",n*280,"rounds",a["rounds"],b["rounds"],flush=True)


def audit(owner):
    from check_m5_cuda_sparseprobe import capture
    binary=hashlib.sha256(EXE.read_bytes()).hexdigest()
    for item in PANEL:
        n=item["length"]
        for d in (1,3):
            path=Path(f"bench/m5_stream_cuda_sparsemtp16_{n}_{d}.json")
            if binary!=hashlib.sha256(EXE.read_bytes()).hexdigest():
                raise ValueError("binary drift")
            if not path.exists():
                row=capture(owner,item,4,True,exe=EXE,compact=True,overlap=True,cli=True,cap=256,depth=d)
                row["binary"]=binary
                with path.open("x") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                    f.write("\n")
                time.sleep(6)
        if controls(item)[0]["binary"]!=binary:
            raise ValueError("stale audit")
        subprocess.run([sys.executable,"-B",__file__,owner,"compare",str(n)],check=True)
        time.sleep(4)


def schedule():
    for item in PANEL:
        refs=controls(item)
        for k,idx in enumerate((0,1,1,0,1,0,0,1)):
            yield f"sparsemtptime16_{item['length']}_{k}",item,k,4,refs[idx]


if __name__=="__main__":
    if len(sys.argv)==4 and sys.argv[2]=="compare":
        compare(sys.argv[1],int(sys.argv[3]))
    else:
        if len(sys.argv)>1:
            from check_m5_cuda_sparsect import run
            audit(sys.argv[1])
            run(sys.argv[1],exe=EXE,schedule=schedule,compact=True)
        report(schedule,"depth",(1,3))
