"""Audit the standalone exact-tail CLI on GPU against default ordered routes."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import struct
import time
from check_m5_cuda_warmcli import BASE, LAB, guarded_cli

EXE = LAB/"m5_exacttail.exe"
CASES = (1,3,4,7)


def capture(owner,i,enabled,*,exe=EXE,pre_side=None,timing=None,fill=None,verify_fill=False,split=False,balanced=False,retain=None,docs=False):
    if docs and not (timing and split and pre_side and exe in (LAB/"m5_fileread.exe",LAB/"m5_promptkeep.exe")):
        raise ValueError("unexpected document mode")
    build="halfdocs" if docs else "maxchunk"
    panel_tag="halfdocscompact_0" if docs else "maxchunk16_0"
    ref = json.loads(Path(f"bench/m5_stream_cuda_{panel_tag}.json").read_bytes())
    if hashlib.sha256((LAB/f"m5_resident_{build}.exe").read_bytes()).hexdigest()!=ref["binary"]:
        raise ValueError("panel build drift")
    task = ref["rows"][i]
    src = (LAB/f"m5_resident_{build}.cu").read_text(encoding="utf-8")
    panel = src.split("    const std::vector<std::vector<int>> panel = ",1)[1].split(";",1)[0]
    ids = json.loads(panel.replace("{","[").replace("}","]"))[i]
    if docs:
        item=json.loads(Path("bench/m5_stream_docs_manifest.json").read_bytes())[i]
        digest=hashlib.sha256(struct.pack(f"<{len(ids)}q",*ids)).hexdigest()
        if (item["sha256"]!=digest or task["task"]!=item["task"]
                or task["generated"]!=256 or item["length"]!=len(ids)):
            raise ValueError("document drift")
    elif len(ids)!=int(re.search(r"\d+$",task["task"])[0]):
        raise ValueError("width drift")
    mem = (ctypes.c_ulonglong*8)()
    mem[0] = ctypes.sizeof(mem)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)) or mem[2]<60*2**30:
        raise SystemExit(75)
    log = LAB/"mtptraces"/f"exacttail-{time.time_ns()}.log"
    route = log.with_suffix(".bin")
    inp = log.with_suffix(".txt")
    inp.write_text(",".join(map(str,ids)))
    full = pre_side is not None
    cmd = [str(exe),str(BASE/"mistral5-nano-packed"),"--release",str(BASE/"mistral5-nano-release"),
           "--ids","@"+str(inp),"--greedy","256" if docs else "96","--stop-end","--mtp","--spec","--side-pick",
           "--spec-fixed","1","--copy-min","0","--expert-places","206" if full else "84","--expert-cache-gb","20" if full else "8.2",
           "--batch-max","512","--route-record",str(route)]
    if balanced and not (timing=="compact" and split and exe in (LAB/"m5_fileread.exe",LAB/"m5_promptkeep.exe")):
        raise ValueError("unexpected cache experiment")
    if timing is not None:
        if timing not in ("full","compact") or not full or not enabled:
            raise ValueError("unexpected timing configuration")
        del cmd[-2:]  # no route tracing in timed runs
        if timing=="compact":
            from check_m5_cuda_mtptrace import BUDGETS
            places,gb,_=BUDGETS["balanced16" if balanced else "fixed16"]
            cmd[cmd.index("--expert-places")+1]=str(places)
            cmd[cmd.index("--expert-cache-gb")+1]=gb
    if enabled:
        cmd.append("--exact-tail")
    if pre_side:
        cmd.append("--prefill-side")
    if split:
        if exe not in (LAB/"m5_halfaudit.exe", LAB/"m5_combined.exe", LAB/"m5_splitread.exe", LAB/"m5_fileread.exe", LAB/"m5_readbytes.exe", LAB/"m5_promptkeep.exe") or not pre_side or not enabled:
            raise ValueError("unexpected split configuration")
        cmd.append("--split-refill")
        if exe==LAB/"m5_combined.exe":
            cmd.append("--file-order")
        elif exe in (LAB/"m5_fileread.exe", LAB/"m5_readbytes.exe", LAB/"m5_promptkeep.exe"):
            cmd.append("--file-read")
    env = {k:v for k,v in os.environ.items() if not k.startswith(("M5_","ENGINE_"))}
    if exe==LAB/"m5_promptkeep.exe":
        if not (split and type(retain) is bool and (timing!="compact" or balanced)):
            raise ValueError("unexpected retention configuration")
        if retain:
            env["M5_PILOT_KEEP"]="1"
    elif retain is not None:
        raise ValueError("unsupported retention executable")
    if fill is not None:
        loaders={LAB/"m5_ioorder.exe":("stock","single","sorted"),LAB/"m5_ioread.exe":("stock","sorted","read")}
        if split:
            loaders[LAB/"m5_splitread.exe"]=("stock","sorted","read")
        if fill not in loaders.get(exe,()) or not timing or not pre_side:
            raise ValueError("unexpected file I/O experiment")
        env["M5_PILOT_FILL"]=fill
    if exe==LAB/"m5_readbytes.exe" and not (verify_fill and split and timing):
        raise ValueError("unverified reader byte mode")
    if verify_fill:
        if fill is None and exe!=LAB/"m5_readbytes.exe":
            raise ValueError("unexpected fill audit")
        env["M5_VERIFY_FILL"]="1"
    mode = "balanced16" if balanced else "fixed16" if timing=="compact" else ("residentfull" if full else "resident16")
    samples = [] if timing else None
    peak,out,rc = guarded_cli(cmd,env,log,owner,mode,29000 if mode=="residentfull" else 16384,telemetry=samples)
    status = log.read_text(errors="replace")
    if retain is not None:
        scale=(16 if balanced else 32) if retain else 0
        if re.findall(r"prompt retention ([0-9]+)",status)!=[str(scale)]:
            raise ValueError(f"unverified retention {log}")
    if exe in (LAB/"m5_fileread.exe", LAB/"m5_readbytes.exe", LAB/"m5_promptkeep.exe"):
        for kind in ("read","order"):
            if re.findall(rf"m5: file-{kind} experts (\d+)",status)!= (["14848"] if split else []):
                raise ValueError(f"unverified reader {log}")
    if exe==LAB/"m5_combined.exe":
        loaded=re.findall(r"m5: file-order experts (\d+)",status)
        if loaded!=(["14848"] if split else []):
            raise ValueError(f"unverified load order {log}")
    if exe in (LAB/"m5_halfaudit.exe", LAB/"m5_combined.exe", LAB/"m5_splitread.exe", LAB/"m5_fileread.exe", LAB/"m5_readbytes.exe", LAB/"m5_promptkeep.exe"):
        sites=re.findall(r"m5: split refill sites (\d+)",status)
        if ((split and (len(sites)!=1 or int(sites[0])<28)) or (not split and sites)
                or "the card chooses, places and fetches the experts itself" not in status
                or "29 of 29 the same bytes" not in status):
            raise ValueError(f"unverified GPU split {log}")
    emitted = re.search(rb"greedy: ([0-9,]+)",out)
    counts = re.search(r"experts, by the card: (\d+) chosen, (\d+) brought",status)
    forks=re.findall(r"m5: wide text forks (\d+)",status)
    expected=28*(len(ids)//512+int(len(ids)%512>=64))
    if forks!=([str(expected)] if pre_side else []):
        raise ValueError(f"unmatched prefill forks {forks}")
    if timing:
        result=re.findall(r"prompt of (\d+) tokens in ([\d.]+) s .*?first token ([\d.]+) s after start; then (\d+) tokens in ([\d.]+) s",status)
        if (rc or not emitted or not counts or len(result)!=1 or not samples or
                f"{2262 if balanced else 1885 if timing=='compact' else 5974} of the 14848 experts" not in status or
                int(result[0][0])!=len(ids) or route.exists() or
                hashlib.sha256(emitted[1]).hexdigest()!=task["output_sha256"] or
                int(counts[1])!=task["choices"]):
            raise ValueError(f"unmatched timing {log}")
        _,read,cold,n,decode=result[0]
        if min(float(read),float(cold),int(n),float(decode))<=0:
            raise ValueError("invalid times")
        return dict(task=task["task"],prompt=len(ids),side=pre_side,choices=int(counts[1]),
                    misses=int(counts[2]),output_sha256=task["output_sha256"],peak_mib=peak,
                    log=log.name,prefill=float(read),cold=float(cold),n=int(n),decode=float(decode),
                    telemetry=samples)
    if (rc or not emitted or not counts or f"{5974 if full else 2436} of the 14848 experts" not in status
            or hashlib.sha256(emitted[1]).hexdigest()!=task["output_sha256"]
            or int(counts[1])!=task["choices"] or not route.exists()
            or not 0<route.stat().st_size<4*(12<<20)):
        raise ValueError(f"unmatched run {log}")
    return dict(task=task["task"],prompt=len(ids),enabled=enabled,choices=int(counts[1]),
                misses=int(counts[2]),output_sha256=task["output_sha256"],peak_mib=peak,
                log=log.name,record=route.name,entries=route.stat().st_size//4,
                digest=hashlib.sha256(route.read_bytes()).hexdigest())


def verify(owner,runs):
    import torch
    import numpy as np
    import check_m5_cuda_panel as gpu
    gpu.owner = owner
    gpu.guard(owner,True)
    torch.cuda.set_per_process_memory_fraction(.10)
    with torch.inference_mode(),torch.device("cuda"):
        for no,row in enumerate(runs):
            gpu.check()
            raw = (LAB/"mtptraces"/row["record"]).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=row["digest"]:
                raise ValueError("changed route")
            x = gpu.upload(np.frombuffer(raw,"<i4"))
            end = torch.where(x==-1)[0]
            sizes = torch.diff(torch.nn.functional.pad(end,(1,0),value=-1))-1
            n = row["prompt"]
            chunks = []
            while n:
                width = n if row["enabled"] and 64<=n<512 else min(512,1<<(n.bit_length()-1))
                chunks.append(width)
                n -= width
            widths = torch.tensor(chunks).repeat_interleave(28)*10
            cut = widths.numel()
            boundary = row["prompt"]*280+cut
            if (not torch.equal(sizes[:cut],widths) or x[-1]!=-1 or
                    len(x)-len(end)!=row["choices"] or x.min()<-1 or x.max()>=29*512):
                raise ValueError(f"invalid route {row}")
            pre = x[:boundary]
            ordered = torch.cat([z.view(28,-1) for z in pre[pre>=0].split([280*w for w in chunks])],dim=1)
            if not (ordered//512==torch.arange(28)[:,None]).all():
                raise ValueError("layer order")
            if no%2==0:
                expected,decode = ordered,x[boundary:]
            elif not torch.equal(ordered,expected) or not torch.equal(x[boundary:],decode):
                raise ValueError("expert order changed")
            row["chunks"] = chunks


if __name__=="__main__":
    owner = sys.argv[1]
    binary = hashlib.sha256(EXE.read_bytes()).hexdigest()
    rows = []
    for i in CASES:
        for enabled in (False,True):
            row = capture(owner,i,enabled)
            rows.append(row)
            print(row["task"],enabled,row["misses"],flush=True)
            time.sleep(5)
    verify(owner,rows)
    if binary!=hashlib.sha256(EXE.read_bytes()).hexdigest():
        raise ValueError("binary drift")
    with Path("bench/m5_stream_cuda_exacttail.json").open("x") as f:
        json.dump(dict(binary=binary,rows=rows),f,indent=2)
        f.write("\n")
