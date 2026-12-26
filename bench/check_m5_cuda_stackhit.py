"""Verify predicted miss counts on the production stack before testing compact retention."""
from pathlib import Path
import hashlib
import json
import sys
import time
from check_m5_cuda_prefixcli import PANEL,EDGE,load,audit

def run(owner=None):
    audit()
    exe=Path(".stream-lab/m5_stackhit.exe")
    binary=hashlib.sha256(exe.read_bytes()).hexdigest()
    replay=load("prefixpressure")
    for item in PANEL+EDGE:
        n=item["length"]
        ref=load(f"prefixcli_{n}_1024")
        plan=replay["cases"][str(n)]["1024"]
        for credit in (0,116):
            idx=replay["arms"].index([5974,credit])
            expected=plan["prefill_misses"][idx]+plan["decode_misses"][idx]
            tag=f"stackhit_{n}_{credit}"
            path=Path(f"bench/m5_stream_cuda_{tag}.json")
            if path.exists() or not owner:
                row=load(tag)
            else:
                from check_m5_cuda_sparseprobe import capture
                row=capture(owner,item,4,True,exe=exe,overlap=True,cli=True,cap=256,blocks=64,
                            amix=4096,grouped=True,prefix_rows=1024,skip_cal=1,hit_credit=credit)
                row.update(binary=binary,prefix_rows=1024,hit_credit=credit)
            if (row["binary"]!=binary or row["hit_credit"]!=credit or row["skip_cal"]!=1
                    or row["misses"]!=expected or plan["digest"]!=ref["digest"]
                    or not 0<row["peak_mib"]<29000 or any(row[k]!=v for k,v in item.items())
                    or any(row[k]!=ref[k] for k in ("slots","choices","digest","generated","output_sha256",
                    "rounds","verified_words","split_sites","wide_forks","blocks","sparse_groups","eos",
                    "grouped","amix","prefix_rows"))):
                raise ValueError((n,credit,expected,row["misses"],row["log"]))
            print(tag,expected,"matched",flush=True)
            if not path.exists():
                with path.open("x") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                    f.write("\n")
                time.sleep(6)

if __name__=="__main__":
    run(sys.argv[1] if len(sys.argv)>1 else None)
