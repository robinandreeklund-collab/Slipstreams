"""Same grouped executable at 2262 slots. Keep 2048 out of the balanced budget."""
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_prefixcli import PANEL,EDGE,EXE,load,audit
from check_m5_cuda_groupcli import report

MATCH=("choices","digest","generated","output_sha256","rounds","verified_words",
       "split_sites","wide_forks","blocks","sparse_groups","eos")

def planning():
    audit()
    history=[load(f"sparsefetchtime16_{n}_{k}") for n in (2499,2560) for k in range(8)]
    if not all(r["slots"]==2262 and 0<r["peak_mib"]<16384 for r in history):
        raise ValueError("unexpected historical budget")
    # Conservative screening estimate only. No credit for lower idle memory.
    baseline=max(r["peak_mib"]-r["telemetry"][0][1] for r in history)
    for width in (1024,2048):
        delta=max(load(f"prefixcli_{item['length']}_{width}")["peak_mib"]-
                  load(f"prefixcli_{item['length']}_512")["peak_mib"] for item in PANEL+EDGE)
        margin=16384-2100-baseline-max(delta,0)
        print(width,"estimated headroom MiB",margin,flush=True)
        if width==1024 and margin<256:
            raise ValueError("insufficient projected headroom")

def controls(item,owner=None):
    n=item["length"]
    stock=load(f"sparsefetch16_{n}" if n>2100 else f"fetchrepeat16_{n}_64")
    refs=[]
    for width in (512,1024):
        tag=f"prefixcli16_{n}_{width}"
        path=Path(f"bench/m5_stream_cuda_{tag}.json")
        ref=load(f"prefixcli_{n}_{width}")
        if width==512 and any(stock[k]!=ref[k] for k in MATCH):
            raise ValueError("historical route mismatch")
        if path.exists() or not owner:
            row=load(tag)
        else:
            from check_m5_cuda_sparseprobe import capture
            row=capture(owner,item,4,True,exe=EXE,overlap=True,cli=True,cap=256,blocks=64,
                        amix=4096,grouped=True,prefix_rows=width,compact=True,balanced=True)
            row.update(binary=ref["binary"],prefix_rows=width)
        if (row["slots"]!=2262 or not 0<row["peak_mib"]<16384 or any(row[k]!=v for k,v in item.items())
                or any(row[k]!=ref[k] for k in MATCH+("binary","prefix_rows","amix","grouped"))
                or (width==512 and row["misses"]!=stock["misses"])
                or not 0<row["misses"]<=row["choices"]):
            raise ValueError((n,width,row["log"]))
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
        refs=controls(item)
        for k,idx in enumerate((0,1,1,0,1,0,0,1)):
            yield f"prefixe2e16_{item['length']}_{k}",item,k,4,refs[idx]

if __name__=="__main__":
    planning()
    if sys.argv[1:]==["--plan"]:
        raise SystemExit(0)
    if len(sys.argv)>1:
        from check_m5_cuda_sparsect import run
        for item in PANEL+EDGE:
            controls(item,sys.argv[1])
        run(sys.argv[1],exe=EXE,schedule=trials,compact=True)
    report(trials,"wide_forks",(112,56))
