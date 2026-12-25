"""Score the actual combined CLI to EOS, fresh state per request; no serving."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import sys
import time

from check_m5_cuda_functional import judge
from check_m5_cuda_mtptrace import BASE, LAB, BUDGETS, guarded_cli


def capture(owner,exe,key,small,file_read,balanced=False, retain=False):
    folder=key if key.startswith("transfer_") else "hold_"+key
    ids=list(map(int,(LAB/folder/"ids.txt").read_text().split(",")))
    ref=json.loads(Path(f"bench/m5_stream_cuda_answer_{key}.json").read_bytes())["input_sha256"]
    if (hashlib.sha256(struct.pack(f"<{len(ids)}q",*ids)).hexdigest()!=ref or
            not 48<=len(ids)<=128 or not all(0<=i<262144 for i in ids)):
        raise ValueError(f"unmatched fixture {key}")
    mem=(ctypes.c_ulonglong*8)()
    mem[0]=ctypes.sizeof(mem)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)) or mem[2]<60*2**30:
        raise SystemExit(75)
    log=LAB/"mtptraces"/f"comboeos-{time.time_ns()}.log"
    mode="balanced16" if balanced else "fixed16" if small else "fixedtime"
    places,gb,limit=BUDGETS[mode]
    cmd=[str(exe),str(BASE/"mistral5-nano-packed"),"--release",str(BASE/"mistral5-nano-release"),
         "--ids",",".join(map(str,ids)),"--greedy","256","--stop-end","--mtp","--spec","--side-pick",
         "--spec-fixed","1","--copy-min","0","--expert-places",str(places),"--expert-cache-gb",gb,
         "--batch-max","512","--exact-tail","--prefill-side","--split-refill","--file-read" if file_read else "--file-order"]
    env={k:v for k,v in os.environ.items() if not k.startswith(("M5_","ENGINE_"))}
    if retain:
        env["M5_PILOT_KEEP"]="1"
    peak,out,rc=guarded_cli(cmd,env,log,owner,mode,limit)
    status=log.read_text(errors="replace")
    if retain and re.findall(r"prompt retention ([0-9]+)",status)!=[str(16 if small else 32)]:
        raise ValueError(f"unverified retention {log}")
    emitted=re.findall(rb"greedy: ([0-9,]+)",out)
    counts=re.findall(r"experts, by the card: (\d+) chosen, (\d+) brought",status)
    sites=re.findall(r"m5: split refill sites (\d+)",status)
    if (rc or len(emitted)!=1 or len(counts)!=1 or len(sites)!=1 or int(sites[0])<28
            or re.findall(r"wide text forks (\d+)",status)!=[str(28 if len(ids)>=64 else 0)]
            or re.findall(r"file-read experts (\d+)",status)!=(["14848"] if file_read else [])
            or "file-order experts 14848" not in status or "29 of 29 the same bytes" not in status
            or f"the card chooses, places and fetches the experts itself ({places*29} places)" not in status):
        raise ValueError(f"unverified GPU path {log}")
    tokens=list(map(int,emitted[0].split(b",")))
    score,=judge([key],[tokens])
    return dict(task=key,prompt=len(ids),input_sha256=ref,generated=len(tokens),slots=places*29,
                choices=int(counts[0][0]),misses=int(counts[0][1]),peak_mib=peak,log=log.name,
                output_sha256=hashlib.sha256(emitted[0]).hexdigest(),**score)


def run(owner,small, *, file_read=False, balanced=False, retain=False):
    if balanced and not (file_read and small):
        raise ValueError("unexpected reader budget")
    budget="compact" if small else "full"
    if retain and (not file_read or balanced!=small):
        raise ValueError("unexpected retention configuration")
    tag="promptkeep" if retain else "fileread" if file_read else "combined"
    series="keepeos" if retain else "cacheeos" if balanced else "readeos" if file_read else "comboeos"
    audit=json.loads(Path(f"bench/m5_stream_cuda_{tag}.json").read_bytes())
    exe=LAB/f"m5_{tag}.exe"
    original=json.loads(Path("bench/m5_stream_cuda_func16_funcbase.json").read_bytes())["rows"]
    prior=json.loads(Path(f"bench/m5_stream_cuda_halves{budget}_1.json").read_bytes())["rows"]
    keys=["code","tool","sv",*json.loads(Path("bench/m5_stream_transfer_ids.json").read_bytes())]
    if len(set(keys))!=11 or len(keys)!=11:
        raise ValueError("fixture count")
    for key,a,b in zip(keys,original,prior,strict=True):
        if hashlib.sha256(exe.read_bytes()).hexdigest()!=audit["binary"]:
            raise ValueError("combined binary drift")
        path=Path(f"bench/m5_stream_cuda_{series}{budget}_{key}.json")
        if path.exists():
            row=json.loads(path.read_bytes())
        else:
            row=capture(owner,exe,key,small,file_read,balanced,retain)
            row["binary"]=audit["binary"]
        if (row["binary"]!=audit["binary"] or row["task"]!=key or not row["correct"] or not row["eos"]
                or row["slots"]!=(2262 if balanced else 1885 if small else 5974) or row["prompt"]*280!=b["prompt_choices"]
                or not 0<row["peak_mib"]<(16384 if small else 29000)
                or any(row[k]!=a[k] or row[k]!=b[k] for k in ("task","generated","choices","output_sha256","correct","eos"))):
            raise ValueError(f"EOS mismatch {key} {row['log']}")
        print(budget,key,row["generated"],row["peak_mib"],flush=True)
        if not path.exists():
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            time.sleep(6)


if __name__=="__main__":
    run(sys.argv[1],False)
