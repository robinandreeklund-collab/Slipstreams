"""CUDA expert payload counters for prompt, first token and total."""
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from check_m5_cuda_sparsefit16 import PANEL,load
from check_m5_cuda_sparseprobe import capture,LAB,DIR

EXE=LAB/"m5_payload.exe"


def run(owner,compact=False,skip_cal=None,small=False):
    if small and (not compact or skip_cal is not None):
        raise ValueError("small requires stock compact mode")
    exe=EXE if skip_cal is None else LAB/"m5_calbytes.exe"
    series="payload" if skip_cal is None else f"calbytes{skip_cal}"
    budget="small" if small else "16" if compact else "full"
    binary=hashlib.sha256(exe.read_bytes()).hexdigest()
    for item in PANEL:
        n=item["length"]
        ref=dict(load(f"sparsedecode16_{n}_4"),blocks=128) if small else load(f"sparsefetch{budget}_{n}")
        path=Path(f"bench/m5_stream_cuda_{series}{budget}_{n}.json")
        if path.exists():
            row=json.loads(path.read_bytes())
        else:
            row=capture(owner,item,4,False,exe=exe,compact=compact,skip_cal=skip_cal,overlap=True,cli=True,
                        cap=256,balanced=compact and not small,blocks=ref["blocks"])
            row["binary"]=binary
        if row["binary"]!=binary or any(row[k]!=ref[k] for k in (
                "slots","choices","misses","generated","input_sha256","output_sha256","rounds",
                "verified_words","split_sites","wide_forks","blocks","sparse_groups","eos")):
            raise ValueError("unmatched payload control")
        if skip_cal is not None and row["skip_cal"]!=skip_cal:
            raise ValueError("calibration arm drift")
        log=(DIR/row["log"]).read_text(errors="replace")
        phases=re.findall(r"m5: payload (\w+) (\d+) (\d+) (\d+) (\d+)",log)
        if [a[0] for a in phases]!=["warm","prompt","first","end"]:
            raise ValueError((row["log"],phases))
        totals={}
        prev=[0]*3
        stride=2*(4096*768//2+4096*768//32)
        for phase,whole,w1,w2,size in phases:
            b=list(map(int,(whole,w1,w2)))
            if (int(size)!=stride or b[0]%stride or b[1]!=b[2] or b[1]%(stride//2)
                    or any(x<y for x,y in zip(b,prev))):
                raise ValueError((row["log"],phases))
            totals[phase]=b
            prev=b
        delta=sum(prev)-sum(totals["first"])
        if sum(prev)-sum(totals["warm"])!=stride*row["misses"] or not 0<delta<sum(prev) or not prev[1]:
            raise ValueError((row["log"],phases,row["misses"]))
        if skip_cal is not None:
            base=load(f"payload{budget}_{n}") if not skip_cal else load(f"calbytes0{budget}_{n}")
            if skip_cal and (base["binary"]!=binary or row["warm_graphs"]!=base["warm_graphs"]):
                raise ValueError("unmatched graph capture")
            original=base["cumulative_bytes_whole_w1_w2"]
            saved=sum(original["warm"])-sum(totals["warm"])
            if ((not skip_cal and saved) or delta!=base["decode_bytes"] or
                    any(sum(original[k])-sum(totals[k])!=saved for k in totals)):
                raise ValueError("unexpected post-warm traffic drift")
            row["warm_bytes_saved"]=saved
        row.update(cumulative_bytes_whole_w1_w2=totals,decode_bytes=delta)
        print(n,budget,totals,"MiB per subsequent token",round(delta/(row["generated"]-1)/2**20,2),flush=True)
        if not path.exists():
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            time.sleep(6)


if __name__=="__main__":
    run(sys.argv[1])
