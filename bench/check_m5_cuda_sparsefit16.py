"""Same sparse CLI, matched 256-token decode at 65 and 78 places per layer."""
import hashlib
import json
from pathlib import Path
import sys
import time
from statistics import median
from check_m5_cuda_sparsecli16 import EXE
from report_m5_cuda_sparsect import check,load

PANEL=json.loads(Path("bench/m5_stream_sparselong_manifest.json").read_bytes())


def controls(item):
    n=item["length"]
    a=load(f"sparsedecode16_{n}_4")
    b=load(f"sparsefit16_{n}")
    if (a["slots"]!=1885 or b["slots"]!=2262 or not 0<b["peak_mib"]<16384 or
            any(a[k]!=b[k] for k in ("binary","cli","cap","input_sha256","output_sha256","generated",
                "digest","choices","rounds","verified_words","eos","sparse_groups","wide_forks","split_sites"))):
        raise ValueError("unmatched controls")
    return [dict(r,overlap=True) for r in (a,b)]


def audit(owner):
    from check_m5_cuda_sparseprobe import capture
    for item in PANEL:
        n=item["length"]
        path=Path(f"bench/m5_stream_cuda_sparsefit16_{n}.json")
        binary=hashlib.sha256(EXE.read_bytes()).hexdigest()
        if binary!=load(f"sparsedecode16_{n}_4")["binary"]:
            raise ValueError("binary drift")
        if not path.exists():
            row=capture(owner,item,4,True,exe=EXE,compact=True,overlap=True,cli=True,cap=256,balanced=True)
            row["binary"]=binary
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            time.sleep(6)
        a,b=controls(item)
        print(n,"identical route bytes",b["choices"],"misses",a["misses"],b["misses"],"peak",b["peak_mib"],flush=True)


def schedule():
    for item in PANEL:
        refs=controls(item)
        for k,idx in enumerate((0,1,1,0,1,0,0,1)):
            yield f"sparsefittime16_{item['length']}_{k}",item,k,4,refs[idx]


def report(schedule=schedule,field="slots",arms_order=(1885,2262)):
    logs=set()
    results={}
    for tag,item,k,w,ref in schedule():
        row=load(tag)
        check(row,item,k,w,ref,logs)
        if row[field]!=ref[field]:
            raise ValueError(f"unexpected {field} in {tag}")
        results.setdefault(item["length"],{arm:[] for arm in arms_order})[row[field]].append(row)
    for n,arms in results.items():
        for slots,rows in arms.items():
            if len(rows)!=4:
                raise ValueError("unbalanced comparisons")
            print(n,slots,"decode tok/s",round(sum(r["generated"]-1 for r in rows)/sum(r["decode_s"] for r in rows),2),
                  "prefill tok/s",round(4*n/sum(r["prefill_s"] for r in rows),2),
                  "peak MiB",max(r["peak_mib"] for r in rows),"misses",rows[0]["misses"])
            for r in rows:
                r["total_s"]=r["cold_s"]+r["decode_s"]
        for key in ("prefill_s","cold_s","decode_s","total_s","window_ms"):
            d=[100*(b[key]/a[key]-1) for a,b in zip(*arms.values(),strict=True)]
            print(key,"paired median %",round(median(d),2),"wins",sum(x<0 for x in d))


if __name__=="__main__":
    if len(sys.argv)>1:
        from check_m5_cuda_sparsect import run
        audit(sys.argv[1])
        run(sys.argv[1],exe=EXE,schedule=schedule,compact=True)
    report()
