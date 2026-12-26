"""Audit expert bytes on the same baseline and optimized CLI paths as stacke2e."""
from pathlib import Path
import hashlib
import json
import sys
import time
from check_m5_cuda_stacke2e import PANEL,EDGE,arms,load
from check_m5_cuda_payloadfull import payload,LAB

def run(owner=None):
    exe=LAB/"m5_stackbytes.exe"
    binary=hashlib.sha256(exe.read_bytes()).hexdigest()
    for item in PANEL+EDGE:
        n=item["length"]
        base=load(f"groupbytesfull_{n}")
        before=base["cumulative_bytes_whole_w1_w2"]
        if payload(base)!=(before,base["decode_bytes"]):
            raise ValueError("counter parser drift")
        for arm,ref in enumerate(arms(item)):
            tag=f"stackbytes_{n}_{arm}"
            path=Path(f"bench/m5_stream_cuda_{tag}.json")
            if path.exists() or not owner:
                row=load(tag)
            else:
                from check_m5_cuda_sparseprobe import capture
                row=capture(owner,item,4,False,exe=exe,overlap=True,cli=True,cap=256,blocks=64,
                            amix=ref["amix"],grouped=bool(arm),prefix_rows=ref["prefix_rows"],skip_cal=arm)
                row["binary"]=binary
            if (row["binary"]!=binary or not 0<row["peak_mib"]<29000 or any(row[k]!=v for k,v in item.items())
                    or any(row.get(k)!=ref.get(k) for k in ("slots","choices","misses","generated","output_sha256",
                    "rounds","verified_words","split_sites","wide_forks","blocks","sparse_groups","eos","grouped",
                    "amix","skip_cal","warm_graphs","warm_places"))):
                raise ValueError((n,arm,row["log"]))
            totals,delta=payload(row)
            warm=sum(totals["warm"])
            prompt=sum(totals["prompt"])-warm
            if totals["prompt"]!=totals["first"]:
                raise ValueError("unexpected first token traffic")
            if arm:
                single=load(f"singleprefix_{n}")
                if warm>=sum(before["warm"]) or prompt!=single["prompt_bytes"] or delta!=single["decode_bytes"]:
                    raise ValueError("combined path traffic drift")
            elif totals!=before:
                raise ValueError("baseline traffic drift")
            fields=dict(cumulative_bytes_whole_w1_w2=totals,prompt_bytes=prompt,decode_bytes=delta)
            if path.exists() and any(row[k]!=v for k,v in fields.items()):
                raise ValueError("saved counters changed")
            print(tag,"GB warm/prompt/decode",*[round(v/1e9,3) for v in (warm,prompt,delta)],flush=True)
            if not path.exists():
                with path.open("x") as f:
                    json.dump(dict(row,**fields),f,indent=2,allow_nan=False)
                    f.write("\n")
                time.sleep(6)

if __name__=="__main__":
    run(sys.argv[1] if len(sys.argv)>1 else None)
