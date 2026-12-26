import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_sparseprobe import capture,EXE
from report_m5_cuda_sparsect import trials,check,load


def run(owner,*,exe=EXE,schedule=trials,compact=False):
    logs=set()
    for tag,item,k,w,ref in schedule():
        selected=exe(ref) if callable(exe) else exe
        if hashlib.sha256(selected.read_bytes()).hexdigest()!=ref["binary"]:
            raise ValueError("unverified sparse CLI")
        path=Path(f"bench/m5_stream_cuda_{tag}.json")
        if path.exists():
            row=load(tag)
        else:
            row=capture(owner,item,w,False,exe=selected,compact=compact,overlap=ref.get('overlap',False),
                        cli=ref.get('cli',False),cap=ref.get('cap',64),balanced=ref.get('slots')==2262,
                        blocks=ref.get('blocks'),depth=ref.get('depth'),split_grid=ref.get('split_grid'),
                        skip_cal=ref.get('skip_cal'),smooth=ref.get('smooth'),headtwo=ref.get('headtwo'),
                        sidefour=ref.get('sidefour'),amix=ref.get('amix'),grouped=ref.get('grouped',False),
                        wideprefix=ref.get('wideprefix',False),prefix_rows=ref.get('prefix_rows'))
            row.update(position=k,binary=ref["binary"])
        check(row,item,k,w,ref,logs)
        print(tag,w,row["prefill_s"],row["peak_mib"],flush=True)
        if not path.exists():
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            time.sleep(6)


if __name__=="__main__":
    run(sys.argv[1])
