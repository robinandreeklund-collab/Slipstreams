"""Profile wide prefill on actual prompt chunks. Timings kept apart from ABBA."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_warmcli import LAB,launch


def parse(row,side,trace):
    log=(LAB/"mtptraces"/row["log"]).read_text(errors="replace").splitlines()
    def values(prefix):
        return [list(map(int,l.split()[1:])) for l in log if l.startswith(prefix+" ")]
    meta=values("pre_topology")
    stamps=values("pre_times")
    if len(meta)!=len(row['rows']) or len(stamps)!=(sum(x[3] for x in meta) if trace else 0):
        raise ValueError("coverage")
    for j,(m,r) in enumerate(zip(meta,row["rows"],strict=True)):
        seq,actual,profile,count,rows=m
        length=r["prompt_choices"]//280
        widths=[512]*(length//512)+([length%512] if length%512>=64 else [])
        if (seq!=j or actual!=int(side) or profile!=int(trace) or
                count!=28*len(widths) or rows!=28*sum(widths)):
            raise ValueError(f"unexpected topology {m} length {length}")
        if not trace:
            continue
        chunks=[v for v in stamps if v[0]==j]
        if len(chunks)!=count:
            raise ValueError("missing samples")
        misses=0
        for i,v in enumerate(chunks):
            _,idx,li,width,miss,a,b,c,d,e,f,g,h=v
            if (idx!=i or li!=i%28 or width!=widths[i//28] or not 0<=miss<=512 or
                    not (0<a<=b<=e<=f<=h and a<=c<=d<=g<=h) or
                    (not side and not (b<=c and d<=e and f<=g))):
                raise ValueError(f"invalid sample {v}")
            misses+=miss
        if misses>r["prompt_misses"] or (sum(widths)==length and misses!=r["prompt_misses"]):
            raise ValueError(f"inconsistent fetches {j}")
    row.update(side=side,profile=trace,coverage=meta,stamps=stamps)


def run(owner,small):
    budget="16" if small else "full"
    binary=hashlib.sha256((LAB/"m5_resident_prefside.exe").read_bytes()).hexdigest()
    prior=json.loads(Path(f"bench/m5_stream_cuda_fixdoc{budget}_1.json").read_bytes())
    for i,side in enumerate((True,False,False,True,True,False)):
        trace=i<2
        path=Path(f"bench/m5_stream_cuda_prefside{budget}_{i}.json")
        if path.exists():
            row=json.loads(path.read_bytes())
        else:
            row=launch(owner,"prefside",small,second=True,onepass=True,keep=True,pre_side=side,pre_trace=trace)
            parse(row,side,trace)
        if (row["arm"]!="prefside" or row["binary"]!=binary or row["side"]!=side or
                row["profile"]!=trace or row["slots"]!=prior["slots"]):
            raise ValueError("build drift")
        for x,y in zip(row["rows"],prior["rows"],strict=True):
            if any(x[k]!=y[k] for k in ("task","generated","choices","drafts","output_sha256",
                    "prompt_choices","prompt_misses","decode_misses","windows","paused","copies")):
                raise ValueError(f"reference mismatch {path} {x['task']}")
        print(budget,i,side,trace,row["peak_mib"],flush=True)
        if not path.exists():
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            time.sleep(5)


if __name__=="__main__":
    for small in (False,True):
        run(sys.argv[1],small)
