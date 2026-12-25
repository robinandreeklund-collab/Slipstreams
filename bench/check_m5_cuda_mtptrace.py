"""Capture CUDA MTP routes in the standalone instrumented CLI; never start a server."""
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import time
from check_m5_cuda_unpack import guard

LAB = Path(".stream-lab")
BASE = Path.home()/".cache/inferensmotor"
KEYS = "breadth_en dispatch_sv breadth_de dispatch_fr breadth_es dispatch_zh breadth_ja dispatch_ar".split()


def capture(key,owner,arm="mtptrace"):
    if arm not in ("mtptrace","fixedbase","fixedcredit"):
        raise ValueError("unexpected capture")
    binary = LAB/("m5_credit.exe" if arm=="fixedcredit" else "m5_route.exe")
    path = Path("bench/m5_stream_cuda_"+arm+"_"+key+".json")
    if path.exists():
        return
    ids = LAB/key/"ids.txt"
    tokens = list(map(int,ids.read_text().split(",")))
    digest = hashlib.sha256(struct.pack(f"<{len(tokens)}q",*tokens)).hexdigest()
    prior = json.loads(Path("bench/m5_stream_cuda_evaltrace_"+key+".json").read_bytes())
    if digest!=prior["input_sha256"]:
        raise ValueError("input drift")
    folder = LAB/"mtptraces"
    folder.mkdir(exist_ok=True)
    tag = key+"-"+str(time.time_ns())
    route = folder/(tag+".bin")
    log = folder/(tag+".log")
    cmd = [str(binary),str(BASE/"mistral5-nano-packed"),"--release",
           str(BASE/"mistral5-nano-release"),"--ids","@"+str(ids),"--greedy","96",
           "--stop-end","--mtp","--spec","--side-pick","--expert-places","139",
           "--expert-cache-gb","14","--route-record",str(route)]
    if arm!="mtptrace":
        cmd.extend(["--spec-fixed","1","--copy-min","0"])
    environ = {k:v for k,v in os.environ.items() if not k.startswith(("M5_","ENGINE_"))}
    peak = guard(owner,True)
    with log.open("xb") as err:
        proc = subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=err,env=environ)
        start = time.monotonic()
        try:
            while proc.poll() is None:
                used = int(subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=memory.used",
                          "--format=csv,noheader,nounits"],text=True,timeout=5).strip())
                peak = max(peak,used)
                if (not 0<used<26500 or time.monotonic()-start>180 or (LAB/"pause.flag").exists()
                        or Path("../slipstream-handoff/engine/tools/gpu.lock/owner").read_text().strip()!=owner
                        or any(Path("..").glob("slip*/bench/results/codex-chat/interactive.flag"))):
                    raise SystemExit(75)
                time.sleep(.25)
            output = proc.stdout.read()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    status = log.read_text(errors="replace")
    if proc.returncode or not route.exists() or "FULL:" in status:
        print(log,status[-640:],flush=True)
        raise ValueError("route capture failed")
    raw = route.read_bytes()
    trace = hashlib.sha256(raw).hexdigest()
    dest = folder/(trace+".bin")
    if not dest.exists():
        route.rename(dest)
    if dest.read_bytes()!=raw:
        raise ValueError("trace persistence")
    generated = re.search(rb"greedy: ([0-9,]+)",output)
    card = re.search(r"experts, by the card: (\d+) chosen, (\d+) brought",status)
    if not generated or not card:
        print(log,status[-480:],flush=True)
        raise ValueError("missing CLI counters")
    result = dict(task=key,input_sha256=digest,prompt=len(tokens),routes=trace,entries=len(raw)//4,
                  output_sha256=hashlib.sha256(generated[1]).hexdigest(),generated=generated[1].count(b",")+1,
                  choices=int(card[1]),misses=int(card[2]),peak_mib=peak,log=log.name,
                  binary=hashlib.sha256(binary.read_bytes()).hexdigest())
    print(key,result["generated"],result["choices"],result["misses"],peak,flush=True)
    with path.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")


if __name__=="__main__":
    for key in KEYS:
        capture(key,sys.argv[1])
        time.sleep(4)
