"""Compare grouped baseline to grouped QKV plus index key. Shadow only on traces."""
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from check_m5_cuda_groupcli import EXE,PANEL,EDGE,controls as baseline,load,report

from functools import partial


def log(row):
    return (Path(".stream-lab/mtptraces")/row["log"]).read_text(errors="replace")


def controls(item,series,owner=None):
    join=Path(f'.stream-lab/m5_{series}.exe')
    n=item["length"]
    ref=baseline(item,"full")[1]
    tag=f"{series}_{n}"
    path=Path(f"bench/m5_stream_cuda_{tag}.json")
    if path.exists() or not owner:
        row=load(tag)
    else:
        from check_m5_cuda_sparsect import capture
        row=capture(owner,item,4,True,exe=join,overlap=True,cli=True,cap=256,blocks=64,amix=4096,grouped=True)
        row["binary"]=hashlib.sha256(join.read_bytes()).hexdigest()
    label='gd' if series=='gdpair' else 'ik'
    matches=re.findall(rf"m5: {label} audit (\d+) (\d+) (\d+)",log(row))
    if len(matches)!=1:
        raise ValueError("missing projection audit")
    width,checked,bad=map(int,matches[0])
    if (bad or width!={"ikjoin":128,"iqjoin":640,"gdpair":18528}[series] or checked!=row["rounds"]*(32 if series=="gdpair" else 8)*2*width or row.get("checked",checked)!=checked
            or row["binary"]!=hashlib.sha256(join.read_bytes()).hexdigest() or ref["binary"]==row["binary"] or not 0<row["peak_mib"]<29000
            or any(row[k]!=v for k,v in item.items())
            or any(row[k]!=ref[k] for k in ("slots","choices","misses","generated","digest","grouped","amix",
                    "output_sha256","rounds","eos","verified_words","split_sites","wide_forks","blocks","sparse_groups"))):
        raise ValueError((n,matches,row["log"]))
    if not path.exists():
        row.update(checked=checked,bad=bad,**{("projection_width" if series=="gdpair" else "index_width"):width})
        with path.open("x") as f:
            json.dump(row,f,indent=2,allow_nan=False)
            f.write("\n")
        print(n,checked,"verified",flush=True)
        time.sleep(6)
    return ref,dict(row,overlap=True)


def schedule(series):
    for item in PANEL:
        refs=controls(item,series)
        for k,idx in enumerate((0,1,1,0,1,0,0,1)):
            tag=f"{series}time_{item['length']}_{k}"
            if Path(f"bench/m5_stream_cuda_{tag}.json").exists() and re.search(r"m5: (ik|gd) audit",log(load(tag))):
                raise ValueError("timed shadow work")
            yield tag,item,k,4,refs[idx]


def main(series="ikjoin"):
    join=Path(f".stream-lab/m5_{series}.exe")
    hashes=tuple(hashlib.sha256(p.read_bytes()).hexdigest() for p in (EXE,join))
    trials=partial(schedule,series)
    for item in PANEL+EDGE:
        controls(item,series,sys.argv[1] if len(sys.argv)>1 else None)
    if len(sys.argv)>1:
        from check_m5_cuda_sparsect import run
        run(sys.argv[1],exe=lambda r:join if r["binary"]==hashes[1] else EXE,schedule=trials)
    report(trials,"binary",hashes)


if __name__=="__main__":
    main()
