"""Mistral server --ids comparison. No network or service. One process per arm."""
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import time
from check_m5_cuda_prefixcli import PANEL,EDGE

LAB=Path(".stream-lab")
EXE=LAB/"m5_offline.exe"

def parser(exe):
    for args in ([],["0"],["4096x"],["4096","--amix-from","8192"],["4096"],
                 ["4096","--spec"],["4096","--mix-group"],["4096","--spec","--mix-group","--row"]):
        p=subprocess.run([str(exe),"no-model","--amix-from",*args,"--ids","no-file"],capture_output=True,timeout=10)
        if p.returncode!=2 or b"--amix-from" not in p.stderr:
            raise ValueError((args,p.returncode,p.stderr[:150]))

def capture(owner,threshold,exe=EXE,sparse=False,wide=False,profile=False,select=False,early=True,trace=False,pressure=None,blocks=128,split=False,guard16=False,grid=None,credit=None,scratch=None,rotate=None,natural=False,extended=False,short=False,wide96=False,shortpass=None,seed=None,cross=False,tail=None,gate=None,multi=False,ghost=None,tile=None,byte_mode=None):
    from check_m5_cuda_mtptrace import guarded_cli,BASE
    fixture=LAB/"offline-amix.txt"
    prompts=EDGE+PANEL
    if rotate is not None:
        prompts=prompts+json.loads(Path("bench/m5_stream_sparseprobe_manifest.json").read_bytes())
        if rotate not in range(len(prompts)):
            raise ValueError("invalid rotation")
        prompts=prompts[rotate:]+prompts[:rotate]
        fixture=LAB/f"wide-six-{rotate}.txt"
    if natural:
        if rotate is None or exe.name not in ("m5_wideeos27.exe","m5_shortpass27.exe","m5_shortseed27.exe","m5_shorttail27.exe","m5_shortfull27.exe","m5_shortrounds27.exe","m5_widemap27.exe","m5_widefour27.exe","m5_wideeight27.exe","m5_fullmap27.exe","m5_fulleight27.exe","m5_shortfour27.exe","m5_shortbyte27.exe","m5_shortmap27.exe","m5_shortstamp27.exe","m5_shortload27.exe","m5_shortgrid27.exe","m5_shortghost27.exe","m5_shortgate27.exe","m5_gatemap27.exe","m5_gateeight27.exe","m5_widegate27.exe","m5_widefull27.exe","m5_widebins27.exe","m5_widepair27.exe"):
            raise ValueError("natural EOS requires dedicated offline binary and panel")
        fixture=LAB/f"wide-eos-{rotate}.txt"
    if extended:
        if not natural:
            raise ValueError("extended requires EOS")
        fixture=LAB/f"wide-end-{rotate}.txt"
    cap=1536 if extended else 1024 if natural else 256
    if short:
        from check_m5_cuda_mtptrace import KEYS
        if not natural or extended or not wide or profile or rotate not in (0,4):
            raise ValueError("unexpected short chat configuration")
        prompts=[]
        if cross:
            KEYS="dispatch_en breadth_sv dispatch_de breadth_fr dispatch_es breadth_zh dispatch_ja breadth_ar".split()
        for key in KEYS[rotate:]+KEYS[:rotate]:
            panel="budgetpair" if cross else "evaltrace"
            item=json.loads(Path(f"bench/m5_stream_cuda_{panel}_{key}.json").read_bytes())
            if cross: item["prompt_length"]=item["positions"]
            if not 0<item["prompt_length"]<384:
                raise ValueError("not a short prompt")
            prompts.append(dict(length=item["prompt_length"],input_sha256=item["input_sha256"],task=key))
        fixture=LAB/(f"short-cross-{rotate}.txt" if cross else f"short-chat-{rotate}.txt")
        cap=512
    if multi:
        if not natural or short or extended or rotate not in (0,4) or not wide:
            raise ValueError("unexpected multilingual panel")
        if (guard16,pressure,exe.name) not in ((True,"7.6","m5_widegate27.exe"),(False,"20","m5_widefull27.exe"),(True,"7.6","m5_widepair27.exe"),(True,"7.6","m5_gatemap27.exe"),(True,"7.6","m5_gateeight27.exe")):
            raise ValueError("unexpected multilingual panel")
        prompts=json.loads(Path("bench/m5_stream_widemulti_manifest.json").read_bytes())
        if len(prompts)!=8 or any(not 384<=r["length"]<=3072 for r in prompts):
            raise ValueError("invalid multilingual lengths")
        prompts=prompts[rotate:]+prompts[:rotate]
        fixture=LAB/f"wide-multi-{rotate}.txt"
    paired=exe.name=="m5_widepair27.exe"
    if paired:
        if not multi or gate not in (0,50):
            raise ValueError("unexpected paired pilot")
        fixture=LAB/f"wide-pair-{rotate}.txt"
    lines=[]
    for item in prompts:
        n=item["length"]
        source=LAB/item["task"]/"ids.txt" if short else LAB/f"sparseprobe-{n}.txt"
        if multi:
            source=LAB/f"widemulti-{n}.txt"
        ids=list(map(int,source.read_text().split(",")))
        if hashlib.sha256(struct.pack(f"<{n}q",*ids)).hexdigest()!=item["input_sha256"]:
            raise ValueError("input drift")
        lines.append(f"{cap} "+" ".join(map(str,ids)))
    data=("\n".join(lines)+"\n").encode()
    if not fixture.exists():
        with fixture.open("xb") as f:
            f.write(data)
    if fixture.read_bytes()!=data:
        raise ValueError("fixture changed")
    log=LAB/"mtptraces"/f"offline-{time.time_ns()}.log"
    cmd=[str(exe),str(BASE/"mistral5-nano-packed"),"--ids",str(fixture),"--spec","--spec-fixed","1",
         "--copy-min","0","--mix-group","--amix-from",str(threshold),"--expert-cache-gb","20",
         "--no-long-read","--batch-max","256","--fetch-stats"]
    if sparse:
        cmd.append('--sparse-ids')
    env={k:v for k,v in os.environ.items() if not k.startswith(("M5_","ENGINE_"))}
    env["ENGINE_CTX"]="4096"
    if wide:
        if sparse:
            raise ValueError("incompatible schedules")
        cmd.remove("--no-long-read")
    if wide:
        env['M5_LOGIT_CHECK']='1'
    if select:
        env.update(M5_SELECT_FETCH="1",M5_ROUTE_EARLY=str(int(early)))
    if blocks not in (64,128):
        raise ValueError("unsupported grid")
    env["M5_FORK_FETCH_BLOCKS"]=str(blocks)
    if split:
        cmd.append("--split-ids")
    if grid is not None:
        if not split or grid not in ((24,32,34) if exe.name in ("m5_shortgrid27.exe","m5_shortload27.exe") else (32,48,64,96)):
            raise ValueError("invalid split grid")
        env["M5_SPLIT_GRID27"]=str(grid)
    if credit is not None:
        if credit not in (0,116) or (scratch is not None and exe.name not in ("m5_widearena27.exe","m5_wideeos27.exe","m5_shortpass27.exe","m5_shortseed27.exe","m5_shorttail27.exe","m5_shortfull27.exe","m5_shortrounds27.exe","m5_widemap27.exe","m5_widefour27.exe","m5_wideeight27.exe","m5_fullmap27.exe","m5_fulleight27.exe","m5_shortfour27.exe","m5_shortbyte27.exe","m5_shortmap27.exe","m5_shortstamp27.exe","m5_shortload27.exe","m5_shortgrid27.exe","m5_shortghost27.exe","m5_shortgate27.exe","m5_gatemap27.exe","m5_gateeight27.exe","m5_widegate27.exe","m5_widefull27.exe","m5_widebins27.exe","m5_widepair27.exe")):
            raise ValueError("invalid credit")
        env["M5_CREDIT27"]=str(credit)
    if scratch is not None:
        env["M5_SCRATCH27"]=str(int(scratch))
    slots=5974
    if pressure:
        slots={"20":5974,"12":3567,"10":2987,"9":2668,"8.2":2436,"7.6":2262,"7.8":2320,"8":2378}[pressure]
        cmd[cmd.index("--expert-cache-gb")+1]=pressure
        env.update(M5_COMPACT_SCRATCH="1",M5_SINGLE_BUFFER="1",M5_PREFILL_FIT_AUTO="1")
    if trace:
        env["M5_TRACE_TRANSFERS"]="1"
    if profile:
        env["M5_PROFILE"]="1"
    if shortpass is not None:
        if not short or wide96 or shortpass not in (0,1,2):
            raise ValueError("shortpass configuration")
        env["M5_SHORT_PASS27"]=str(shortpass)
    if seed is not None:
        if seed not in (0,4,8,16,32) or shortpass not in (1,2) or exe.name not in ("m5_shortseed27.exe","m5_shorttail27.exe","m5_shortfull27.exe","m5_shortrounds27.exe","m5_shortfour27.exe","m5_shortbyte27.exe","m5_shortmap27.exe","m5_shortstamp27.exe","m5_shortload27.exe","m5_shortgrid27.exe","m5_shortghost27.exe","m5_shortgate27.exe"):
            raise ValueError("invalid prompt seed")
        env["M5_SHORT_SEED27"]=str(seed)
    if exe.name in ("m5_fullmap27.exe","m5_fulleight27.exe") and (pressure!="20" or guard16 or gate is not None or not natural or short):
        raise ValueError("invalid desktop cache")
    if byte_mode is not None:
        short_byte=short and seed==16 and exe.name in ("m5_shortbyte27.exe","m5_shortfour27.exe")
        wide_byte=not short and natural and gate is None and exe.name in ("m5_widefour27.exe","m5_wideeight27.exe","m5_fulleight27.exe")
        gated_byte=exe.name=="m5_gateeight27.exe" and not short and natural and gate==50
        if byte_mode not in (0,1,2) or grid!=32 or not (short_byte or wide_byte or gated_byte):
            raise ValueError("unexpected W2 mode")
        env["M5_BYTE27"]=str(byte_mode)
    if tile is not None:
        if tile not in (0,4,17) or grid!=24 or exe.name!="m5_shortload27.exe":
            raise ValueError("unexpected tile")
        env["M5_TILE27"]=str(tile)
    if ghost is not None:
        if ghost not in (0,464) or seed!=16 or gate!=0 or exe.name!="m5_shortghost27.exe" or not guard16:
            raise ValueError("unexpected ghost profile")
        env["M5_GHOST27"]=str(ghost)
    if tail is not None:
        if tail not in (0,4) or seed not in (4,8,16) or exe.name!="m5_shorttail27.exe":
            raise ValueError("tail configuration")
        env["M5_TAIL27"]=str(tail)
    if gate is not None:
        if gate not in (0,30,50) or exe.name not in ("m5_shortload27.exe","m5_shortgrid27.exe","m5_shortghost27.exe","m5_shortgate27.exe","m5_gatemap27.exe","m5_gateeight27.exe","m5_widegate27.exe","m5_widefull27.exe","m5_widebins27.exe","m5_widepair27.exe"):
            raise ValueError("unexpected gate")
        env["M5_GATE27"]=str(gate)
    if wide96:
        if not short or not wide:
            raise ValueError("wide96 requires short chat")
        cmd.extend(["--long-read","96"])
    elif short:
        env["M5_PROFILE"]="short"
    samples=[]
    if guard16 and pressure not in ("7.6","7.8"):
        raise ValueError("unexpected compact budget")
    guard_mode,limit=(("balanced16" if pressure=="7.6" else "wide80x16"),16384) if guard16 else ("residentfull",29000)
    guard_record={}
    peak,out,rc=guarded_cli(cmd,env,log,owner,guard_mode,limit,telemetry=samples,commit_gib=90,guard_record=guard_record)
    s=log.read_text(errors="replace")
    if rc or "ready in" not in s or "listening on" in s or "the card chooses" not in s:
        raise ValueError((rc,log,s[-450:]))
    stop_ids=set(map(int,re.findall(r"^m5: stop-id=(\d+)",s,re.M)))
    if bool(stop_ids)!=natural:
        raise ValueError(("EOS configuration",log))
    rows=[]
    for i,item in enumerate(prompts):
        prefix=rf"\[serve\] {i}: "
        token,=re.findall(rf"^REQ {i}: ([0-9 ]+)$",out.decode().replace("\r",""),re.M)
        n,first,count,rate=re.findall(prefix+r"(\d+) prompt tokens, first token after ([\d.]+) ms, (\d+) tokens, ([\d.]+) tokens/s",s)[0]
        misses,choices,host,size,total=map(int,re.findall(prefix+r"fetch-stats card_fetches=(\d+) card_miss_layers=\d+ card_choices=(\d+) host_fetches=(\d+) expert_bytes=(\d+) fetch_bytes=(\d+)",s)[0])
        ids=token.split()
        ends=int(ids[-1]) in stop_ids
        if (int(n)!=item["length"] or not 1<int(count)<=cap or len(ids)!=int(count) or host
                or (int(count)<cap and not ends) or any(int(v) in stop_ids for v in ids[:-1])
                or not 0<misses<=choices or size*misses!=total or float(rate)<=0):
            raise ValueError((log,i,n,count,misses,host))
        rows.append(dict(length=int(n),first_ms=float(first),rate=float(rate),choices=choices,misses=misses,
                         fetch_bytes=total,digest=hashlib.sha256(token.encode()).hexdigest()))
        if short:
            rows[-1]["task"]=item["task"]
        if short and not wide96:
            read_bytes,=re.findall(prefix+r"short-read limit=256 fetch_bytes=(\d+)",s)
            rows[-1].update(task=item["task"],short_bytes=int(read_bytes))
        if natural:
            rows[-1].update(prefix1024=hashlib.sha256(" ".join(ids[:1024]).encode()).hexdigest(),generated=len(ids),eos=ends,
                prefix256=hashlib.sha256(" ".join(ids[:256]).encode()).hexdigest())
        if wide:
            checksum,=re.findall(prefix+r"prefill-logits: ([a-f0-9]{16})",s)
            rows[-1]["logits"]=checksum
    if wide and (f"prompts of {96 if wide96 else 384} tokens or more are read in wide pieces" not in s or
                 f"{slots} of the 14848 experts" not in s):
        raise ValueError(("wide reader not available",log))
    detail=[line for line in s.splitlines() if "profile-read " in line or "profile-piece " in line or "profile-route " in line]
    if wide and profile and [int(n) for n in re.findall(r"profile-read tokens=(\d+)",s)] != [r["length"] for r in rows]:
        raise ValueError(("wide path fallback",log))
    transfers=[int(x) for x in re.findall(r"selective-fetch: \d+ positions, \d+ experts, (\d+) bytes",s.split("[serve] ready in")[-1])]
    if len(transfers)!=(len(prompts) if select and (not short or wide96) else 0):
        raise ValueError(("unexpected selective fetch",log,transfers))
    if trace:
        events=[tuple(map(int,m)) for m in re.findall(
            r"wide-transfer rows=(\d+) selective=(\d+) early=(\d+) bytes=(\d+)",s.split("[serve] ready in")[-1])]
        for (n,sel,route,moved),r in zip(events,[] if short and not wide96 else rows,strict=True):
            if (n!=r["length"]//8*8 or sel!=select or route!=(select and early) or moved<=0):
                raise ValueError(("wide event mismatch",log,events))
            r["wide_bytes"]=moved
        if select and (not short or wide96) and transfers!=[r["wide_bytes"] for r in rows]:
            raise ValueError("selective bytes mismatch")
    sites=re.findall(r"split refill sites (\d+)",s)
    if split and (len(sites)!=1 or int(sites[0])<=0):
        raise ValueError(("missing split kernel",log))
    if grid is not None and re.findall(r"split-grid27=(\d+) base=(\d+)",s)!=[(str(grid),str(blocks))]:
        raise ValueError(("grid mismatch",log))
    if credit is not None and re.findall(r"widehit27 credit=(\d+)",s)!=[str(credit)]*len(prompts):
        raise ValueError(("credit mismatch",log))
    arena=re.findall(r"scratch27 rows=256 arena_bytes=\d+ overlay_saved=(\d+)",s)
    reserve=re.findall(rf"scratch27 slots={slots} ew_saved=(\d+)",s)
    if scratch is not None and (len(arena)!=int(scratch) or len(reserve)!=int(scratch)):
        raise ValueError(("scratch mismatch",log))
    if shortpass is not None:
        forks,=re.findall(r"shortpass27 forks=(\d+)",s)
        if f"shortpass27 mode={shortpass}" not in s or (int(forks)>0)!=(shortpass==2):
            raise ValueError(("shortpass dispatch",log))
    if seed is not None and re.findall(r"shortseed27 scale=(\d+)",s)!=[str(seed)]*len(prompts):
        raise ValueError(("seed dispatch",log))
    if tail is not None and re.findall(r"tail27 weight=(\d+)",s)!=[str(tail)]*len(prompts):
        raise ValueError(("tail dispatch",log))
    if byte_mode is not None and re.findall(r"byte27 mode=(\d+)",s)!=[str(byte_mode)]:
        raise ValueError("W2 dispatch")
    if tile is not None and re.findall(r"tile27 mode=(\d+)",s)!=[str(tile)]:
        raise ValueError("tile mismatch")
    if ghost is not None and re.findall(r"ghost27 horizon=(\d+)",s)!=[str(ghost)]*len(prompts):
        raise ValueError("ghost dispatch")
    if gate is not None:
        if f"m5: gate27 threshold={gate}\n" not in s:
            raise ValueError("gate mismatch")
        schedule=[gate]*len(rows)
        if paired:
            schedule=[50*int((i%4 in (1,2)) ^ (gate==50)) for i in range(8)]
            actual=re.findall(r"paired27 request=(\d+) gate=(\d+)",s)
            if actual!=[(str(i),str(g)) for i,g in enumerate(schedule)]:
                raise ValueError("paired schedule mismatch")
        for i,r in enumerate(rows):
            total,narrow,broad=map(int,re.search(rf"\[serve\] {i}: (\d+) rounds, .*?windows of 1, 2, 4: (\d+), (\d+), 0;",s).groups())
            if total!=narrow+broad or (not schedule[i] and narrow):
                raise ValueError("width mismatch")
            r.update(rounds=total,narrow=narrow)
            if paired:
                r["threshold_pct"]=schedule[i]
    return dict(byte_mode=byte_mode,tile=tile,ghost=ghost,gate=gate,tail=tail,cross=cross,seed=seed,shortpass=shortpass,wide96=wide96,short=short,rotate=rotate,credit=credit,scratch=scratch,saved_bytes=sum(map(int,arena+reserve)),idle_mib=guard_record["idle_mib"],grid=grid,guard_mode=guard_mode,limit=limit,split=split,sites=sites,blocks=blocks,slots=slots,pressure=pressure,early=select and early,transfers=transfers,wide=wide,profile=profile,detail=detail,sparse=sparse,threshold=threshold,peak_mib=peak,log=log.name,rows=rows,telemetry=samples,
                binary=hashlib.sha256(exe.read_bytes()).hexdigest(),input_sha256=hashlib.sha256(data).hexdigest())

def main(owner=None):
    for exe in (EXE,LAB/"serve-amix/serve-m5-stage.exe"):
        parser(exe)
    print("both parser checks passed",flush=True)
    ref=None
    for i,t in enumerate((8192,4096,4096,8192)):
        path=Path(f"bench/m5_stream_cuda_offline_{i}.json")
        if path.exists() or not owner:
            row=json.loads(path.read_bytes())
        else:
            row=capture(owner,t)
        ref=ref or row
        if (row["threshold"]!=t or not 0<row["peak_mib"]<29000 or row["binary"]!=hashlib.sha256(EXE.read_bytes()).hexdigest()
                or row["input_sha256"]!=ref["input_sha256"] or any(a[k]!=b[k] for a,b in zip(row["rows"],ref["rows"],strict=True)
                for k in ("length","digest","choices","misses","fetch_bytes"))):
            raise ValueError(("unmatched offline control",i,row["log"]))
        print(i,t,row["peak_mib"],[r["rate"] for r in row["rows"]],flush=True)
        if not path.exists():
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            time.sleep(6)

if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else None)
