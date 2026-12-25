"""Validate dense-trace sparse demand against both matched profiles and real partials."""
import json
from pathlib import Path
import re
import sys
import time
from check_m5_cuda_warmcli import LAB,launch


def read(name):
    return json.loads(Path("bench/m5_stream_"+name+".json").read_bytes())


def run(owner,small):
    budget="16" if small else "full"
    path=Path(f"bench/m5_stream_cuda_w2map{budget}.json")
    if path.exists():
        return
    ref=read(f"cuda_fixdoc{budget}_1")
    previous=read("cuda_binsdoc")[budget+"_combo"]["breakdown"]["by_layer"]
    probe=read("cuda_w2clifull_0") if not small else None
    row=launch(owner,"w2map",small,second=True,onepass=True,keep=True)
    log=(LAB/"mtptraces"/row["log"]).read_text(errors="replace")
    names=re.findall(r"^mask_layer (\d+) (layers\.\d+)\.$",log,re.M)
    if len(names)!=28 or sorted(int(i) for i,_ in names)!=list(range(28)):
        raise ValueError(f"unverified layer prefixes {names}")
    records=[list(map(int,l.split()[1:])) for l in log.splitlines() if l.startswith("mask_row ")]
    if len(records)!=16*28:
        raise ValueError("incomplete coverage")
    for j,(x,y) in enumerate(zip(row["rows"],ref["rows"],strict=True)):
        if any(x[k]!=y[k] for k in ("task","output_sha256","generated","choices","drafts","windows","prompt_misses","decode_misses")):
            raise ValueError(f"drift {j}")
        for li,values in enumerate(records[j*28:(j+1)*28]):
            seq,index,n,miss,active,fill,restore,remaining,resident=values
            if (seq!=j or index!=li or n!=x["drafts"] or not 0<=fill<=active<=n*20480
                    or not 0<=restore<=min(miss,resident) or not restore<=remaining<=restore*1024
                    or fill+remaining>miss*1024 or resident>512):
                raise ValueError(f"impossible demand {values}")
            if probe and li>=26:
                p=probe["rows"][j]
                if miss!=p["partial_misses"][li-26] or restore!=p["restored"][li-26]:
                    raise ValueError("physical refill disagreement")
    layers=[]
    for li,p in enumerate(previous):
        n,miss,active,fill,restore,remaining,resident=map(sum,zip(*(v[2:] for v in records[li::28])))
        if miss!=p["misses"] or n!=p["layers"] or not miss:
            raise ValueError(f"profile drift {li}")
        net=miss*1024-fill-restore*1024
        layers.append(dict(index=li,prefix=dict(names)[str(li)],visits=n,misses=miss,
            active_fraction=active/(n*20480),filled_groups=fill,restore=restore,remaining=remaining,
            dense_bytes=miss*3342336,decode_saved_bytes=(miss*1024-fill)*1536,
            net_saved_bytes=net*1536,prior_exposed_ms=p["exposed"]/1e6))
    row.update(layers=layers,records=records)
    print(budget,row["peak_mib"],flush=True)
    with path.open("x") as f:
        json.dump(row,f,indent=2,allow_nan=False)
        f.write("\n")
    time.sleep(5)


if __name__=="__main__":
    for small in (False,True):
        run(sys.argv[1],small)
