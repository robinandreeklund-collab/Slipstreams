"""CUDA timestamp profile for real selected layers and real misses."""
from pathlib import Path
import hashlib
import json
import sys
import time
from check_m5_cuda_forkdoc import counters
from check_m5_cuda_warmcli import LAB,launch


def read(key):
    return json.loads(Path("bench/m5_stream_cuda_"+key+".json").read_bytes())


def run(owner,small):
    budget="16" if small else "full"
    if not Path(f"bench/m5_stream_cuda_w2map{budget}.json").exists():
        raise SystemExit(75)
    mapping=read("w2map"+budget)["records"]
    digest=hashlib.sha256((LAB/"m5_resident_w2clock.exe").read_bytes()).hexdigest()
    for partial in (False,True):
        label="partial" if partial else "dense"
        path=Path(f"bench/m5_stream_cuda_w2clock{budget}_{label}.json")
        if path.exists():
            if json.loads(path.read_bytes())["binary"]!=digest:
                raise ValueError("binary drift")
            continue
        ref=read(f"w2target{budget}_{int(not partial)}")
        row=launch(owner,"w2clock",small,second=True,onepass=True,keep=True,partial=partial)
        log=(LAB/"mtptraces"/row["log"]).read_text(errors="replace")
        if f"w2cli {int(partial)} 2 4\n" not in log or row["binary"]!=digest:
            raise ValueError("wrong variant")
        records=[list(map(int,l.split()[1:])) for l in log.splitlines() if l.startswith("w2cost ")]
        fields="rounds fetch first patch second tail late shared".split()
        bins={li:[[0]*len(fields) for _ in range(21)] for li in (2,4)}
        for seq,li,m,*v in records:
            if not (0<=seq<16 and li in bins and 0<=m<=20 and len(v)==len(fields) and v[0]>0):
                raise ValueError("bad bucket")
            bins[li][m]=[x+y for x,y in zip(bins[li][m],v,strict=True)]
        for i,(x,y,ft) in enumerate(zip(row["rows"],ref["rows"],counters(row["log"]),strict=True)):
            if (ft["layers"]!=28*x["drafts"] or any(x[k]!=y[k] for k in
                ("task","generated","choices","drafts","output_sha256","prompt_misses","decode_misses","windows"))):
                raise ValueError(f"unmatched prompt {i}")
            for li in bins:
                vs=[v for v in records if v[:2]==[i,li]]
                if (sum(v[3] for v in vs)!=x["drafts"] or
                    sum(v[2]*v[3] for v in vs)!=mapping[28*i+li][3]):
                    raise ValueError("incomplete timestamp coverage")
        row.update(partial=partial,fields=fields,bins=bins)
        with path.open("x") as f:
            json.dump(row,f,indent=2,allow_nan=False)
            f.write("\n")
        print(budget,label,row["peak_mib"],flush=True)
        time.sleep(5)


if __name__=="__main__":
    for small in (False,True):
        run(sys.argv[1],small)
