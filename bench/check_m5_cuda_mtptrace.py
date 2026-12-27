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


# Per-layer slots, decimal cache GB and observed whole-card MiB ceiling.
BUDGETS = {"balanced16": (78, "7.6", 16384), "fixedtime": (206, "20", 29000), "fixed16": (65, "6.4", 16384),
           "fit16": (84, "8.2", 16384), "adaptive16": (84, "8.2", 16384),
           "fork16": (84, "8.2", 16384), "forkfull": (206, "20", 29000)}


def guarded_cli(cmd,environ,log,owner,mode,limit,telemetry=None,*,commit_gib=None,guard_record=None):
    import tempfile
    def commit_guard(minimum):
        import ctypes
        mem=(ctypes.c_ulonglong*8)()
        mem[0]=ctypes.sizeof(mem)
        # MEMORYSTATUSEX.ullAvailPageFile: remaining process/system commit.
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)) or mem[4]<minimum*2**30:
            print("commit guard",mem[4]//2**20,"MiB remaining",flush=True)
            raise SystemExit(75)
    if commit_gib is not None:
        commit_guard(commit_gib)
    peak = guard(owner,True)
    if guard_record is not None:
        guard_record['idle_mib']=peak
    # Two additional slots per layer consume 185 MiB. Preserve at least
    # the 78-slot headroom and the same hard stop on sampled total use.
    if mode=="wide80x16" and (peak>=1900 or limit!=16384):
        raise SystemExit(75)
    if mode=="balanced16" and (peak>=2100 or limit!=16384):
        raise SystemExit(75)
    if (mode=="fixed16" and peak>=2200) or (mode in ("fit16","adaptive16","fork16","resident16") and peak>=1750):
        raise SystemExit(75)
    with log.open("xb") as err, tempfile.TemporaryFile() as out:
        proc = subprocess.Popen(cmd,stdout=out,stderr=err,env=environ)
        start = time.monotonic()
        try:
            while proc.poll() is None:
                if commit_gib is not None:
                    commit_guard(6)
                fields="memory.used"
                if telemetry is not None:
                    fields+=",clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,pcie.link.gen.current,pcie.link.width.current"
                sample=subprocess.check_output(["nvidia-smi","-i","0","--query-gpu="+fields,
                          "--format=csv,noheader,nounits"],text=True,timeout=5).strip().split(",")
                used=int(sample[0])
                if telemetry is not None:
                    telemetry.append([round(time.monotonic()-start,3),used,*[float(v) for v in sample[1:]]])
                peak = max(peak,used)
                if (not 0<used<limit or time.monotonic()-start>180 or (LAB/"pause.flag").exists()
                        or Path("../slipstream-handoff/engine/tools/gpu.lock/owner").read_text().strip()!=owner
                        or any(Path("..").glob("slip*/bench/results/codex-chat/interactive.flag"))):
                    raise SystemExit(75)
                time.sleep(.25)
            out.seek(0)
            output = out.read()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    return peak,output,proc.returncode


def capture(key,owner,arm="mtptrace", trial=None, mode="fixedtime"):
    if arm not in ("mtptrace","fixedbase","fixedcredit"):
        raise ValueError("unexpected capture")
    binary = LAB/("m5_credit.exe" if arm=="fixedcredit" else "m5_route.exe")
    profile = mode in ("fork16","forkfull")
    if profile:
        if arm!="fixedcredit" or trial!=0:
            raise ValueError("unexpected profiler invocation")
        binary = LAB/"m5_fork.exe"
    path = Path("bench/m5_stream_cuda_"+arm+"_"+key+".json")
    if trial is not None:
        places,gb,limit = BUDGETS[mode]
        slots = places*29
        path = Path(f"bench/m5_stream_cuda_{mode}_{key}_{trial}.json")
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
    if arm!="mtptrace" and mode!="adaptive16":
        cmd.extend(["--spec-fixed","1","--copy-min","0"])
    if trial is not None:
        import ctypes
        mem = (ctypes.c_ulonglong*8)()
        mem[0] = ctypes.sizeof(mem)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)) or mem[2]<60*2**30:
            raise SystemExit(75)
        cmd[cmd.index("--expert-places")+1] = str(places)
        cmd[cmd.index("--expert-cache-gb")+1] = gb
        i = cmd.index("--route-record")
        del cmd[i:i+2]
    environ = {k:v for k,v in os.environ.items() if not k.startswith(("M5_","ENGINE_"))}
    if profile:
        environ["M5_TIME_FORKS"] = "1"
    peak,output,rc = guarded_cli(cmd,environ,log,owner,mode,limit if trial is not None else 26500)
    status = log.read_text(errors="replace")
    if rc or (trial is None and not route.exists()) or "FULL:" in status:
        print(log,status[-640:],flush=True)
        raise ValueError("route capture failed")
    raw,trace = b"",None
    if trial is None:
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
    if trial is not None:
        timing = re.search(r"prompt of (\d+) tokens in ([\d.]+) s .*?first token ([\d.]+) s after start; then (\d+) tokens in ([\d.]+) s \(([\d.]+) tokens/s",status)
        if not timing or f"{slots} of the 14848 experts" not in status or int(timing[1])!=len(tokens) or int(timing[4])+1!=result["generated"]:
            raise ValueError(f"unexpected timing or cache: {log}")
        result.update(arm=arm,trial=trial,slots=slots,prefill_s=float(timing[2]),cold_first_s=float(timing[3]),
                      decode_s=int(timing[4])/float(timing[6]),tps=float(timing[6]))
        if mode=="adaptive16":
            counters = re.search(r"m5: spec: (\d+) rounds, (\d+) words .*?windows of 1, 2, 4: (\d+), (\d+), (\d+); the copy (\d+) rounds, (\d+) words; (\d+) drafts; (\d+) rounds paused",status)
            if not counters:
                raise ValueError(f"missing MTP counters: {log}")
            rounds,words,w1,w2,w4,copies,copied,drafts,paused = map(int,counters.groups())
            if rounds!=w1+w2+w4 or not rounds or words<result["generated"]-1:
                raise ValueError(f"inconsistent adaptive schedule: {log}")
            result.update(schedule="adaptive",rounds=rounds,words=words,windows=[w1,w2,w4],
                          copies=copies,copied=copied,drafts=drafts,paused=paused)
        if profile:
            lines = [l.split() for l in status.splitlines() if l.startswith("pilot_fork ")]
            fields = "layers fetch late exposed bad serial_layers serial_fetch shared overlap tail routed_last".split()
            if len(lines)!=1:
                raise ValueError(f"fork timestamps missing: {log}")
            ft = dict(zip(fields,map(int,lines[0][1:]),strict=True))
            widths = {}
            for line in status.splitlines():
                if line.startswith("pilot_width "):
                    index,*values = line.split()[1:]
                    widths[index] = dict(zip(["layers","misses","exposed","fetch"],map(int,values),strict=True))
            if (not ft["layers"] or ft["bad"] or ft["exposed"]>min(ft["fetch"],ft["late"])
                    or ft["overlap"]>min(ft["shared"],ft["fetch"]) or ft["routed_last"]>ft["layers"]
                    or any(sum(w[k] for w in widths.values())!=ft[k] for k in ("layers","fetch","exposed"))):
                raise ValueError(f"invalid fork timestamps: {log}")
            result.update(fork_ns=ft,widths=widths)
        del result["routes"],result["entries"]
    print(key,result["generated"],result["choices"],result["misses"],peak,flush=True)
    with path.open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")


if __name__=="__main__":
    for key in KEYS:
        capture(key,sys.argv[1])
        time.sleep(4)
