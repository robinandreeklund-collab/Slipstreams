"""Matched full-cache diagnostic arms with frozen 64-block controls."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_sparsefit16 import PANEL,load,report


def controls(item,trial,owner=None):
    series,field,arms,exe=trial
    n=item["length"]
    ref=load(f"fetchrepeatfull_{n}_64" if n in (2052,2054) else f"sparsefetchfull_{n}")
    rows=[]
    for grid in arms:
        path=Path(f"bench/m5_stream_cuda_{series}full_{n}_{grid}.json")
        binary=hashlib.sha256(exe.read_bytes()).hexdigest()
        if owner and not path.exists():
            from check_m5_cuda_sparseprobe import capture
            row=capture(owner,item,4,True,exe=exe,overlap=True,cli=True,cap=256,blocks=64,**{field:grid})
            row["binary"]=binary
        else:
            row=json.loads(path.read_bytes())
        expected=ref["misses"]
        if field=="smooth" and grid:
            replay=load("smoothcredit")
            case=replay["cases"][f"{n}_5974"]
            if case["digest"]!=ref["digest"]:
                raise ValueError("stale retention trace")
            expected+=case["total"][replay["labels"].index("log112")]-case["total"][0]
        if row["misses"]!=expected:
            raise ValueError(f"{n} {grid} misses {row['misses']} vs {expected} in {row['log']}")
        if (row["binary"]!=binary or row[field]!=grid or row["slots"]!=5974
                or not 0<row["peak_mib"]<29000 or any(row[k]!=v for k,v in item.items())
                or any(row[k]!=ref[k] for k in ("blocks","digest","choices","rounds","generated",
                     "output_sha256","verified_words","split_sites","wide_forks","sparse_groups","eos","cap"))):
            raise ValueError(f"unmatched {series} {n} {grid}")
        if not path.exists():
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            print(n,grid,"verified",row["choices"],flush=True)
            time.sleep(6)
        rows.append(dict(row,overlap=True))
    return rows


def schedule(trial):
    series=trial[0]
    for item in PANEL:
        refs=controls(item,trial)
        for k,idx in enumerate((0,1,1,0,1,0,0,1)):
            yield f"{series}timefull_{item['length']}_{k}",item,k,4,refs[idx]


def main(series,field,arms):
    from functools import partial
    exe=Path(f".stream-lab/m5_{series}.exe")
    trial=(series,field,arms,exe)
    trials=partial(schedule,trial)
    if len(sys.argv)>1:
        from check_m5_cuda_sparsect import run
        for item in PANEL:
            controls(item,trial,sys.argv[1])
        run(sys.argv[1],exe=exe,schedule=trials)
    report(trials,field,arms)


if __name__=="__main__":
    main("splitgrid","split_grid",(64,32))
