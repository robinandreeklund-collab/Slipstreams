"""Full production CLI stack against masked 512-row baseline, same 64-block refill."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_prefixcli import PANEL,EDGE,EXE,load,audit
from check_m5_cuda_groupcli import controls,report

def arms(item,owner=None):
    n=item["length"]
    binary=hashlib.sha256(EXE.read_bytes()).hexdigest()
    stock=controls(item,"full")[0]
    rows=[]
    for arm,ref in enumerate((stock,load(f"prefixcli_{n}_2048"))):
        tag=f"stackcheck_{n}_{arm}"
        path=Path(f"bench/m5_stream_cuda_{tag}.json")
        if path.exists() or not owner:
            row=load(tag)
        else:
            from check_m5_cuda_sparseprobe import capture
            row=capture(owner,item,4,True,exe=EXE,overlap=True,cli=True,cap=256,blocks=64,
                        amix=ref["amix"],grouped=bool(arm),prefix_rows=ref.get("prefix_rows"),skip_cal=arm)
            row.update(binary=binary,prefix_rows=ref.get("prefix_rows"))
        if (row["binary"]!=binary or row["skip_cal"]!=arm or not 0<row["peak_mib"]<29000
                or any(row[k]!=v for k,v in item.items()) or row["output_sha256"]!=stock["output_sha256"]
                or any(row.get(k)!=ref.get(k) for k in ("slots","choices","misses","digest","generated","output_sha256",
                    "rounds","verified_words","split_sites","wide_forks","blocks","sparse_groups","eos","grouped",
                    "amix","prefix_rows"))):
            raise ValueError((n,arm,row["log"]))
        if not path.exists():
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            print(tag,row["warm_ms"],row["peak_mib"],flush=True)
            time.sleep(6)
        rows.append(dict(row,overlap=True))
    return rows

def trials():
    for item in PANEL+EDGE:
        refs=arms(item)
        for k,idx in enumerate((1,0,0,1,0,1,1,0)):
            tag=f"stacke2e_{item['length']}_{k}"
            if Path(f"bench/m5_stream_cuda_{tag}.json").exists() and load(tag)["skip_cal"]!=idx:
                raise ValueError("calibration arm mismatch")
            yield tag,item,k,4,refs[idx]

if __name__=="__main__":
    audit()
    if len(sys.argv)>1:
        from check_m5_cuda_sparsect import run
        for item in PANEL+EDGE:
            arms(item,sys.argv[1])
        run(sys.argv[1],exe=EXE,schedule=trials)
    report(trials,"skip_cal",(0,1))
