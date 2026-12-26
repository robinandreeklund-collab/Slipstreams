"""Compare retention directly to the original executable, including all overhead."""
import hashlib
from pathlib import Path
import sys
from check_m5_cuda_sparsefit16 import EXE,load,report
from check_m5_cuda_fetchrepeat16 import PANEL
from check_m5_cuda_splitgridfull import controls

CANDIDATE=Path(".stream-lab/m5_smooth.exe")
TRIAL=("smooth","smooth",(1,),CANDIDATE)


def select(ref):
    return CANDIDATE if ref.get("smooth")==1 else EXE


def schedule():
    for item in PANEL:
        n=item["length"]
        base=dict(load(f"fetchrepeatfull_{n}_64"),overlap=True)
        improved,=controls(item,TRIAL)
        for k,idx in enumerate((1,0,0,1,0,1,1,0)):
            yield f"smoothstock_{n}_{k}",item,k,4,(base,improved)[idx]


if __name__=="__main__":
    hashes=tuple(hashlib.sha256(p.read_bytes()).hexdigest() for p in (EXE,CANDIDATE))
    if len(set(hashes))!=2:
        raise ValueError("unmatched binaries")
    if len(sys.argv)>1:
        from check_m5_cuda_sparsect import run
        for item in PANEL:
            controls(item,TRIAL,sys.argv[1])
        run(sys.argv[1],exe=select,schedule=schedule)
    report(schedule,"binary",hashes)
