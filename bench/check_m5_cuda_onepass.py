"""Verify the opt-in m5 CLI and isolate batching from cache-policy changes."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from check_m5_cuda_warmcli import BASE, LAB, guarded_cli, launch


def smoke(owner):
    mem = (ctypes.c_ulonglong*8)()
    mem[0] = ctypes.sizeof(mem)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)) or mem[2]<60*2**30:
        raise SystemExit(75)
    exe = LAB/"m5_onepass.exe"
    task = "breadth_en"
    ref = json.loads(Path(f"bench/m5_stream_cuda_fixedbase_{task}.json").read_bytes())
    cmd = [str(exe),str(BASE/"mistral5-nano-packed"),"--release",str(BASE/"mistral5-nano-release"),
           "--ids","@"+str(LAB/task/"ids.txt"),"--greedy","96","--stop-end","--mtp","--spec","--side-pick",
           "--spec-fixed","1","--copy-min","0","--expert-places","84","--expert-cache-gb","8.2",
           "--batch-max","384","--one-pass"]
    env = {k:v for k,v in os.environ.items() if not k.startswith(("M5_","ENGINE_"))}
    log = LAB/"mtptraces"/f"onepass-{time.time_ns()}.log"
    route = log.with_suffix(".bin")
    cmd.extend(["--route-record",str(route)])
    peak,out,rc = guarded_cli(cmd,env,log,owner,"resident16",16384)
    status = log.read_text(errors="replace")
    ids = re.search(rb"greedy: ([0-9,]+)",out)
    counts = re.search(r"experts, by the card: (\d+) chosen, (\d+) brought.*?in (\d+) layers",status)
    spec = re.search(r"m5: spec: (\d+) rounds, .*?; (\d+) drafts;",status)
    if (rc or not ids or not counts or not spec or "2436 of the 14848 experts" not in status
            or hashlib.sha256(ids[1]).hexdigest()!=ref["output_sha256"]
            or int(counts[1])!=ref["choices"] or not route.exists()
            or route.stat().st_size!=4*(ref["choices"]+28*(1+int(spec[1]))+int(spec[2]))):
        raise ValueError(f"unmatched one-pass smoke {log}")
    prior = json.loads(Path("bench/m5_stream_cuda_exactaudit.json").read_bytes())
    raw = (LAB/"mtptraces"/prior["record"]).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=prior["sha256"] or route.read_bytes()!=raw[:route.stat().st_size]:
        raise ValueError(f"unmatched expert IDs {route}")
    return dict(binary=hashlib.sha256(exe.read_bytes()).hexdigest(),log=log.name,
                output_sha256=ref["output_sha256"],task=task,peak_mib=peak,
                miss_visits=int(counts[3]),route_entries=route.stat().st_size//4,misses=int(counts[2]),rounds=int(spec[1]),drafts=int(spec[2]))


def run(owner):
    results = {}
    path = Path("bench/m5_stream_cuda_onepass_smoke.json")
    if not path.exists():
        info = smoke(owner)
        with path.open("x") as f:
            json.dump(info,f,indent=2)
            f.write("\n")
        print(info,flush=True)
        time.sleep(5)
    results["smoke"] = json.loads(path.read_bytes())
    if results["smoke"]["binary"]!=hashlib.sha256((LAB/"m5_onepass.exe").read_bytes()).hexdigest():
        raise ValueError("smoke build drift")
    for small in (True,False):
        tag = "onepass16" if small else "onepassfull"
        prior = json.loads(Path(f"bench/m5_stream_cuda_{'wide16' if small else 'widefull'}_0.json").read_bytes())
        runs = []
        for i,enabled in enumerate((False,True,True,False)):
            path = Path(f"bench/m5_stream_cuda_{tag}_{i}.json")
            if not path.exists():
                row = launch(owner,"onepass",small,second=True,onepass=enabled)
                row["enabled"] = enabled
                with path.open("x") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                    f.write("\n")
                time.sleep(5)
            row = json.loads(path.read_bytes())
            if (row["enabled"]!=enabled or row["binary"]!=hashlib.sha256((LAB/"m5_resident_onepass.exe").read_bytes()).hexdigest()
                    or any(x[k]!=y[k] for x,y in zip(row["rows"],prior["rows"],strict=True)
                           for k in ("task","generated","choices","output_sha256"))):
                raise ValueError(f"control drift: {path}")
            print(tag,i,enabled,row["peak_mib"],flush=True)
            runs.append(row)
        for enabled in (False,True):
            rows = [r for q in runs if q["enabled"]==enabled for r in q["rows"]]
            decode = sum(r["decode"] for r in rows)
            ttft = sum(r["ttft"] for r in rows)
            emitted = sum(r["generated"] for r in rows)
            results[f"{tag}_{enabled}"] = dict(ttft_s=ttft/len(rows),misses=sum(r["misses"] for r in rows),
                decode_tps=(emitted-len(rows))/decode,request_tps=emitted/(ttft+decode))
    return results


if __name__=="__main__":
    report = run(sys.argv[1])
    print(report)
    with Path("bench/m5_stream_cuda_onepass.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
