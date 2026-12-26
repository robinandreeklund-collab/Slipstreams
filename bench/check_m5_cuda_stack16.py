"""Compare the production stack under the guarded 16 GiB budget, 78 slots per layer."""
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_prefixe2e16 import planning,MATCH,PANEL,EDGE,EXE,load,report

def arms(item,owner=None):
    n=item["length"]
    stock=load(f"sparsefetch16_{n}" if n>2100 else f"fetchrepeat16_{n}_64")
    refs=[]
    for arm in (0,1):
        ref=load(f"prefixcli_{n}_1024" if arm else f"stackcheck_{n}_0")
        tag=f"stack16check_{n}_{arm}"
        path=Path(f"bench/m5_stream_cuda_{tag}.json")
        if path.exists() or not owner:
            row=load(tag)
        else:
            from check_m5_cuda_sparseprobe import capture
            row=capture(owner,item,4,True,exe=EXE,overlap=True,cli=True,cap=256,blocks=64,
                        amix=ref["amix"],grouped=bool(arm),prefix_rows=ref.get("prefix_rows"),
                        compact=True,balanced=True,skip_cal=arm)
            row.update(binary=ref["binary"],prefix_rows=ref.get("prefix_rows"))
        if (row["slots"]!=2262 or not 0<row["peak_mib"]<16384 or row["skip_cal"]!=arm
                or any(row[k]!=v for k,v in item.items()) or row["output_sha256"]!=stock["output_sha256"]
                or any(row.get(k)!=ref.get(k) for k in MATCH+("binary","prefix_rows","amix","grouped"))
                or (not arm and row["misses"]!=stock["misses"]) or not 0<row["misses"]<=row["choices"]):
            raise ValueError((n,arm,row["log"]))
        if not path.exists():
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            print(tag,row["peak_mib"],row["misses"],flush=True)
            time.sleep(6)
        refs.append(dict(row,overlap=True))
    return refs

def trials():
    for item in PANEL+EDGE:
        refs=arms(item)
        for k,idx in enumerate((1,0,0,1,0,1,1,0)):
            yield f"stack16_{item['length']}_{k}",item,k,4,refs[idx]

if __name__=="__main__":
    planning()
    if sys.argv[1:]==["--plan"]:
        for item in PANEL+EDGE:
            n=item["length"]
            stock=load(f"sparsefetch16_{n}" if n>2100 else f"fetchrepeat16_{n}_64")
            a,b=load(f"stackcheck_{n}_0"),load(f"prefixcli_{n}_1024")
            if (a["binary"]!=b["binary"] or any(a[k]!=stock[k] for k in MATCH)
                    or a["output_sha256"]!=b["output_sha256"]):
                raise ValueError("unmatched controls")
            print(n,"matched reference")
        raise SystemExit(0)
    if len(sys.argv)>1:
        from check_m5_cuda_sparsect import run
        for item in PANEL+EDGE:
            arms(item,sys.argv[1])
        run(sys.argv[1],exe=EXE,schedule=trials,compact=True)
    report(trials,"skip_cal",(0,1))
