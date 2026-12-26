"""Reverse order, two new inputs, grouped versus list at the same 4096 threshold."""
from pathlib import Path
import sys
from check_m5_cuda_fetchrepeat16 import PANEL
from check_m5_cuda_mixgroup import controls as group, HASHES, GROUP, EXE, audit, load, report
from check_m5_cuda_amixfull import controls as plain


def controls(item,owner=None):
    _,a=plain(item,owner)
    _,b=group(item,owner)
    if a["amix"]!=4096 or b["amix"]!=4096 or any(a[k]!=b[k] for k in (
            "input_sha256","output_sha256","digest","choices","rounds","misses","generated")):
        raise ValueError("unmatched list versus grouped controls")
    return a,b


def schedule():
    for item in PANEL:
        refs=controls(item)
        for k,idx in enumerate((1,0,0,1,0,1,1,0)):
            tag=f"mixdirect_{item['length']}_{k}"
            if Path(f"bench/m5_stream_cuda_{tag}.json").exists():
                row=load(tag)
                if row["amix"]!=4096 or row["binary"]!=HASHES[idx]:
                    raise ValueError("wrong direct arm")
                if idx:
                    audit(row)
            yield tag,item,k,4,refs[idx]


if __name__=="__main__":
    if len(sys.argv)>1:
        from check_m5_cuda_sparsect import run
        for item in PANEL:
            controls(item,sys.argv[1])
        run(sys.argv[1],exe=lambda r:GROUP if r["binary"]==HASHES[1] else EXE,schedule=schedule)
    report(schedule,"binary",HASHES)
