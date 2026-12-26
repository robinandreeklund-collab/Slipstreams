"""Audit sparse-mask prefill in a fresh CUDA CLI. Do not time traced launches."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import time
from check_m5_cuda_mtptrace import BASE, LAB, guarded_cli

EXE=LAB/"m5_sparseprobe.exe"
DIR=LAB/"mtptraces"


def capture(owner,item,width,trace,*,exe=EXE,compact=False,overlap=False,cli=False,cap=64,balanced=False,blocks=None,depth=None,split_grid=None,skip_cal=None,smooth=None,headtwo=None,sidefour=None,draft_log=False,amix=None,grouped=False,wideprefix=False,prefix_rows=None,hit_credit=None):
    if depth is not None and (depth not in (1,3) or cap!=256 or not cli or not overlap):
        raise ValueError('invalid depth probe')
    if balanced and not compact:
        raise ValueError("compact cache required")
    if cap not in (64,256):
        raise ValueError('invalid decode cap')
    n=item["length"]
    inp=LAB/f"sparseprobe-{n}.txt"
    ids=list(map(int,inp.read_text().split(",")))
    if hashlib.sha256(struct.pack(f"<{n}q",*ids)).hexdigest()!=item["input_sha256"]:
        raise ValueError("input drift")
    if compact:
        from check_m5_cuda_unpack import guard
        # Desktop allocations can briefly outlive a comparison process.
        # Wait only for idle memory pressure, never past a pause or busy GPU.
        idle_limit=2100 if balanced else 2200
        for retry in range(13):
            used=guard(owner,True)
            if used<idle_limit:
                break
            if retry==0:
                print("compact preflight:",used,f"MiB; waiting up to 60s for <{idle_limit}",flush=True)
            if retry==12:
                print("compact guard:",used,"MiB",flush=True)
                raise SystemExit(75)
            time.sleep(5)
    mem=(ctypes.c_ulonglong*8)()
    mem[0]=ctypes.sizeof(mem)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)) or mem[2]<60*2**30:
        raise SystemExit(75)
    log=DIR/f"sparseprobe-{time.time_ns()}.log"
    route=log.with_suffix(".bin")
    places,gb,mode,limit=(65,"6.4","fixed16",16384) if compact else (206,"20","residentfull",29000)
    if balanced:
        places,gb,mode=78,"7.6","balanced16"
    cmd=[str(exe),str(BASE/"mistral5-nano-packed"),"--release",str(BASE/"mistral5-nano-release"),
         "--ids","@"+str(inp),"--greedy",str(cap),"--stop-end","--mtp","--spec","--side-pick",
         "--spec-fixed",str(depth or 1),"--copy-min","0","--expert-places",str(places),"--expert-cache-gb",gb,
         "--batch-max","512","--file-read"]
    if overlap:
        cmd+=["--exact-tail","--prefill-side","--split-refill"]
    if amix is not None:
        if amix not in (4096,8192) or not cli or blocks!=64:
            raise ValueError("invalid amix profile")
        cmd+=["--amix-from",str(amix)]
    if grouped:
        if amix!=4096:
            raise ValueError("group profile requires 4096")
        cmd+=["--mix-group"]
    if draft_log:
        if not trace or depth not in (None,1):
            raise ValueError("fixed one draft traces only")
        cmd+=["--spec-log"]
    if trace:
        cmd+=["--route-record",str(route)]
    env={k:v for k,v in os.environ.items() if not k.startswith(("M5_","ENGINE_"))}
    if prefix_rows is not None:
        if (exe.name not in ("m5_prefixcli.exe","m5_stackbytes.exe","m5_stackhit.exe") or not cli or not grouped or wideprefix
                or prefix_rows not in (512,1024,2048) or (compact and (not balanced or prefix_rows>1024))):
            raise ValueError("unapproved CLI prefix profile")
        if prefix_rows!=512:
            cmd+=["--prefix-rows",str(prefix_rows)]
    if exe.name=="m5_stackhit.exe":
        if hit_credit not in (0,116) or prefix_rows!=1024 or skip_cal!=1:
            raise ValueError("invalid credit profile")
        if hit_credit:
            env["M5_STACK_HIT"]="1"
    elif hit_credit is not None:
        raise ValueError("unexpected credit binary")
    if wideprefix:
        if exe.name not in ("m5_widetime.exe","m5_singletime.exe") or not cli or not grouped or compact:
            raise ValueError("unexpected wide prefix profile")
        env["M5_WIDE_PREFIX"]="1"
    if trace and exe.name == 'm5_gdpair.exe':
        env['M5_GDP_AUDIT']='1'
    if trace and exe.name in ("m5_ikjoin.exe","m5_iqjoin.exe"):
        env["M5_IK_AUDIT"]="1"
    if cli:
        if width not in (0,4) or overlap!=bool(width):
            raise ValueError("invalid CLI arm")
        if width:
            cmd.append("--sparse-prefill")
    else:
        env["M5_PROBE_WIDTH"]=str(width)
    if blocks is not None:
        if blocks not in (64,128):
            raise ValueError("invalid fetch grid")
        env["M5_FORK_FETCH_BLOCKS"]=str(blocks)
    if split_grid is not None:
        if split_grid not in (32,64) or blocks!=64 or not overlap or not cli:
            raise ValueError("invalid split-only grid")
        env["M5_SPLIT_GRID"]=str(split_grid)
    if skip_cal is not None:
        if skip_cal not in (0,1) or not cli or not overlap or blocks not in (None,64) or depth not in (None,1):
            raise ValueError("invalid calibration toggle")
        if exe.name in ("m5_fixedwarm.exe","m5_warmedge.exe","m5_prefixcli.exe","m5_stackbytes.exe","m5_stackhit.exe"):
            if skip_cal:
                cmd.append("--fixed-warmup")
        else:
            env["M5_FIXED_SKIP_CAL"]=str(skip_cal)
    if smooth is not None:
        if smooth not in (0,1) or not cli or not overlap or blocks!=64:
            raise ValueError("invalid smooth retention")
        env["M5_SMOOTH"]=str(smooth)
    if headtwo is not None:
        if headtwo not in (0,1) or not cli or not overlap or blocks!=64 or cap!=256:
            raise ValueError("invalid head comparison")
        env["M5_HEAD2"]=str(2 if headtwo and trace else headtwo)
    if sidefour is not None:
        if sidefour not in (0,1) or not cli or not overlap or blocks!=64 or cap!=256:
            raise ValueError("invalid W2 sidecar comparison")
        env["M5_SIDE_W2"]=str(sidefour)
    samples=[]
    peak,out,rc=guarded_cli(cmd,env,log,owner,mode,limit,telemetry=samples,commit_gib=72 if compact else 90)
    s=log.read_text(errors="replace")
    if hit_credit is not None and s.splitlines().count(f"m5: resident hit credit {hit_credit}")!=1:
        raise ValueError("missing credit marker")
    if split_grid is not None and s.splitlines().count(f"m5: split grid {split_grid} base 64")!=1:
        raise ValueError("unconfirmed split grid")
    if skip_cal is not None:
        warm=re.findall(r"graphs captured ahead: (\d+) graphs in (\d+) ms; (\d+) places",s)
        marker=(s.splitlines().count("m5: fixed warmup without adaptive calibration")==skip_cal
                if exe.name in ("m5_fixedwarm.exe","m5_warmedge.exe","m5_prefixcli.exe","m5_stackbytes.exe","m5_stackhit.exe") else
                s.splitlines().count(f"m5: fixed calibration skipped {skip_cal}")==1)
        if (len(warm)!=1 or int(warm[0][0])<=0 or
                not marker or
                s.count("windows' costs on the card")!=1-skip_cal):
            raise ValueError(f"unverified calibration toggle {log}")
    if smooth is not None and s.splitlines().count(f"m5: smooth retention {smooth}")!=1:
        raise ValueError("unconfirmed retention")
    forks=re.findall(r"wide text forks (\d+)",s)
    sites=re.findall(r"split refill sites (\d+)",s)
    if overlap:
        expected_forks=56 if wideprefix or exe.name in ("m5_wideprefix.exe","m5_widescratch.exe") else 112
        if exe.name=='m5_singletime.exe':
            expected_forks=28 if wideprefix else 56
        if exe.name=="m5_singleprefix.exe":
            expected_forks=28
        if prefix_rows is not None:
            expected_forks=28*(2048//prefix_rows)
        if forks!=[str(expected_forks)] or len(sites)!=1 or int(sites[0])<28:
            raise ValueError(f"missing overlap {log} {forks} {sites}")
    elif forks or sites:
        raise ValueError(f"unexpected overlap {log}")
    emitted=re.findall(rb"greedy: ([0-9,]+)",out)
    counts=re.findall(r"experts, by the card: (\d+) chosen, (\d+) brought",s)
    widths=re.findall(r"GPU mask probe ([0-9 ]+)",s)
    p=width or 1
    expected=[width]+[512]*4+[p]*((n-2048)//p)+[1]*((n-2048)%p)
    if cli:
        groups=re.findall(r"sparse prefill (\d+) four-row groups",s)
        valid=not widths and groups==([str((n-2048)//4)] if width else [])
    else:
        valid=len(widths)==1 and list(map(int,widths[0].split()))==expected
    timings=re.findall(r"prompt of (\d+) tokens in ([\d.]+) s .*?first token ([\d.]+) s after start; then (\d+) tokens in ([\d.]+) s",s)
    if (rc or len(emitted)!=1 or len(counts)!=1 or len(timings)!=1 or not valid
            or route.exists()!=trace or "FULL:" in s
            or "file-read experts 14848" not in s or "29 of 29 the same bytes" not in s
            or f"the card chooses, places and fetches the experts itself ({places*29} places)" not in s):
        raise ValueError(f"unverified GPU path {log}")
    length,prefill,cold,printed,decode=timings[0]
    if int(length)!=n or int(printed)!=emitted[0].count(b",") or not 0<int(printed)<cap:
        raise ValueError(f"unexpected length {log}")
    row=dict(**item,slots=places*29,width=width,log=log.name,peak_mib=peak,generated=int(printed)+1,
             output_sha256=hashlib.sha256(emitted[0]).hexdigest(),choices=int(counts[0][0]),
             misses=int(counts[0][1]),prefill_s=float(prefill),cold_s=float(cold),decode_s=float(decode))
    if amix is not None:
        row["amix"]=amix
    if grouped:
        row["grouped"]=True
    if blocks is not None:
        row["blocks"]=blocks
    if smooth is not None:
        row["smooth"]=smooth
    if skip_cal is not None:
        graphs,ms,places=map(int,warm[0])
        row.update(skip_cal=skip_cal,warm_ms=ms,warm_graphs=graphs,warm_places=places)
    if split_grid is not None:
        row["split_grid"]=split_grid
    if cap==256:
        tokens=list(map(int,emitted[0].split(b",")))
        if 2 in tokens[:-1] or (len(tokens)<cap and tokens[-1]!=2):
            raise ValueError("unexpected EOS")
        rounds=re.findall(r"spec: (\d+) rounds, (\d+) words",s)
        profile=re.findall(r"spec, ms a round, all .*?window batch ([\d.]+), window head .*?, all ([\d.]+)",s)
        # sp_words includes the full final verification window even if emit stops early.
        if len(rounds)!=1 or int(rounds[0][1])-int(printed) not in range((depth or 1)+1) or len(profile)!=1:
            raise ValueError(f"incomplete profile {log}")
        if sidefour is not None:
            prep=re.findall(r"m5: sidecar verified (\d+) bytes (\d+) escapes ([\d.]+) ms",s)
            counters=re.findall(r"m5: sidecar counts (\d+) (\d+) (\d+)",s)
            if len(counters)!=1 or len(prep)!=sidefour:
                raise ValueError(f"missing W2 audit {log}")
            bad,calls,loads=map(int,counters[0])
            if bad or (not sidefour and (calls or loads)) or (sidefour and
                    (int(prep[0][0])!=201326592 or float(prep[0][2])<=0 or
                     calls<4*int(rounds[0][0]) or not 0<loads<=20*calls)):
                raise ValueError(f"invalid W2 counters {log} {prep} {counters}")
            row.update(sidefour=sidefour,side_calls=calls,side_loads=loads,
                       side_escapes=int(prep[0][1]) if prep else 0,
                       side_ms=float(prep[0][2]) if prep else 0.)
        if headtwo is not None:
            checked=int(rounds[0][0]) if headtwo and trace else 0
            marker=f"m5: head2 {2 if checked else headtwo} {headtwo} {checked} 0"
            if s.splitlines().count(marker)!=1:
                raise ValueError(f"unverified head {log} expected {marker}")
            head_ms,=re.findall(r"spec, ms a round, all .*?window head ([\d.]+),",s)
            row.update(headtwo=headtwo,head_checks=checked,head_ms=float(head_ms))
        if depth is not None:
            wins=re.findall(r"windows of 1, 2, 4: (\d+), (\d+), (\d+); the copy 0 rounds, 0 words; (\d+) drafts",s)
            nr=int(rounds[0][0])
            expected=(0,nr,0,nr) if depth==1 else (0,0,nr,3*nr)
            if len(wins)!=1 or tuple(map(int,wins[0]))!=expected:
                raise ValueError(f"unexpected draft windows {wins} {log}")
            row.update(depth=depth)
        row.update(cap=cap,verified_words=int(rounds[0][1]),eos=tokens[-1]==2,rounds=int(rounds[0][0]),
                   window_ms=float(profile[0][0]),round_ms=float(profile[0][1]),
                   first64=hashlib.sha256(b",".join(emitted[0].split(b",")[:64])).hexdigest())
    if cli:
        row.update(cli=True,sparse_groups=int(groups[0]) if groups else 0)
    if overlap:
        row.update(wide_forks=int(forks[0]),split_sites=int(sites[0]))
    if trace:
        row.update(record=route.name,digest=hashlib.sha256(route.read_bytes()).hexdigest())
    else:
        row.update(telemetry=samples,telemetry_fields="seconds mib sm_mhz mem_mhz temp_c power_w util_pct pcie_gen pcie_width".split())
    return row


def compare(owner,paths):
    import torch
    import numpy as np
    import check_m5_cuda_panel as gpu
    gpu.owner=owner
    gpu.guard(owner,True)
    torch.cuda.set_per_process_memory_fraction(.10)
    ordered=[]
    with torch.inference_mode(),torch.device("cuda"):
        for path in paths:
            gpu.check()
            r=json.loads(Path(path).read_bytes())
            raw=(DIR/r["record"]).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=r["digest"]:
                raise ValueError("route drift")
            x=gpu.upload(np.frombuffer(raw,"<i4"))
            stops=torch.where(x==-1)[0]
            sizes=torch.diff(torch.nn.functional.pad(stops,(1,0),value=-1))-1
            if (x[-1]!=-1 or x.min()<-1 or x.max()>=29*512 or (sizes<=0).any()
                    or (sizes%10!=0).any() or x.numel()-stops.numel()!=r["choices"]):
                raise ValueError("invalid route record")
            ids=x[x>=0]
            layers=ids//512
            if (torch.bincount(layers,minlength=29)[:28]<r["length"]*10).any():
                raise ValueError("missing prompt choices")
            # Preserve order within every layer, including all MTP visits.
            ordered.append(ids[torch.argsort(layers,stable=True)])
        if len(ordered)!=2:
            raise ValueError("expected two arms")
        a,b=ordered
        if not torch.equal(a,b):
            size=min(a.numel(),b.numel())
            print("route drift",a.numel(),b.numel(),int((a[:size]!=b[:size]).sum()),flush=True)
            raise ValueError("ordered CUDA choices differ")
        print("verified ordered CUDA choices",a.numel(),flush=True)


def run(owner):
    binary=hashlib.sha256(EXE.read_bytes()).hexdigest()
    for item in json.loads(Path("bench/m5_stream_sparseprobe_manifest.json").read_bytes()):
        paths=[]
        rows=[]
        for width in (0,4):
            path=Path(f"bench/m5_stream_cuda_sparseprobe_{item['length']}_{width}.json")
            if binary!=hashlib.sha256(EXE.read_bytes()).hexdigest():
                raise ValueError("binary drift")
            if path.exists():
                row=json.loads(path.read_bytes())
            else:
                row=capture(owner,item,width,True)
                row["binary"]=binary
                with path.open("x") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                    f.write("\n")
                time.sleep(6)
            if row["binary"]!=binary or row["width"]!=width or any(row[k]!=v for k,v in item.items()):
                raise ValueError("audit drift")
            paths.append(str(path))
            rows.append(row)
            print(item["length"],width,row["choices"],row["peak_mib"],flush=True)
        subprocess.run([sys.executable,"-B",__file__,owner,"compare",*paths],check=True)
        if any(rows[0][k]!=rows[1][k] for k in ("output_sha256","generated","choices")):
            raise ValueError("unmatched response")
        time.sleep(5)


if __name__=="__main__":
    if len(sys.argv)==5 and sys.argv[2]=="compare":
        compare(sys.argv[1],sys.argv[3:])
    else:
        run(sys.argv[1])
