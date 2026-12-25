"""ABBA with real resident expert state, no KV reuse, sequential requests."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from check_m5_cuda_mtptrace import BASE, LAB, KEYS, guarded_cli


def launch(owner,arm,small,blocks=128,record=None,second=False,judge=None,onepass=False,keep=False,policy=None,load4=False,weighted=False,partial=False,pre_side=False,pre_trace=False,compact=False,telemetry=None,halves=False,balanced=False):
    mem = (ctypes.c_ulonglong*8)()
    mem[0] = ctypes.sizeof(mem)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)) or mem[2]<60*2**30:
        raise SystemExit(75)
    profile_doc = arm in ("forkdocbase","forkdoccombo","binsdocbase","binsdoccombo")
    profile_prefix = "bins" if arm.startswith("binsdoc") else "fork"
    variant = arm if arm in ("latepub","gridoc","load4","costdoc","costbins","w2cli","w2map","w2target","w2clock","w2gate","prefside","prefcheck") else None
    split_test = arm in ("halves","halfdocs")
    split_arm = arm
    if split_test:
        if not (pre_side and onepass and keep) or pre_trace or blocks!=128:
            raise ValueError("unexpected split-transfer control")
        if arm=="halfdocs" and (not second or judge is not None):
            raise ValueError("unexpected document settings")
        variant="prefside" if arm=="halfdocs" else "prefcheck"
    elif halves:
        raise ValueError("split transfer requires the diagnostic executable")
    fixed_doc = variant is not None or profile_doc or arm in ("fixdocbase","fixdoccombo")
    exe = LAB/f"m5_resident_{arm}.exe"
    if policy is not None or arm=="policy":
        if arm!="policy" or policy not in ("auto","nocopy","fixed") or not (second and onepass and keep):
            raise ValueError("invalid policy experiment")
        arm = "doccombo"
    if fixed_doc:
        arm = "doccombo" if variant else arm.removeprefix(profile_prefix if profile_doc else "fix")
    slots,gb,mode,limit = (84,"8.2","resident16",16384) if small else (206,"20","residentfull",29000)
    if compact:
        from check_m5_cuda_mtptrace import BUDGETS
        if not small or (variant!="prefcheck" and split_arm!="halfdocs"):
            raise ValueError("compact mode requires the independent 16 GiB check")
        mode="fixed16"
        slots,gb,limit=BUDGETS[mode]
    if balanced:
        if not (small and compact and split_arm=="halfdocs" and halves and telemetry is not None):
            raise ValueError("unexpected balanced cache configuration")
        slots,gb,mode,limit=78,"7.6","balanced16",16384
    functional = judge is not None
    if variant=="prefcheck" and functional:
        arm="eoscombo"
    scored_adaptive = arm in ("eosbase","eoscombo")
    if scored_adaptive and not functional:
        raise ValueError("scoring required")
    if functional and (second or (not scored_adaptive and arm not in ("funcbase","funclinear"))):
        raise ValueError("unexpected functional panel")
    max_tokens = 256 if functional or arm in ("keep","docbase","doccombo") else 96
    cmd = [str(exe),str(BASE/"mistral5-nano-packed"),"--release",str(BASE/"mistral5-nano-release"),
           "--ids","1","--greedy",str(max_tokens),"--stop-end","--mtp","--spec","--side-pick",
           "--spec-fixed","1","--copy-min","0","--expert-places",str(slots),"--expert-cache-gb",gb]
    if scored_adaptive or arm in ("onepass","chunk","maxchunk","docs","dockeep","doctail","docbase","doccombo"):
        cmd.extend(["--batch-max","512" if scored_adaptive or arm in ("maxchunk","docs","dockeep","doctail","docbase","doccombo") else "384"])
        if onepass:
            cmd.append("--one-pass")
    elif onepass:
        raise ValueError("unexpected one-pass mode")
    adaptive = scored_adaptive or arm in ("autobase","autolinear","docs","dockeep","doctail","docbase","doccombo")
    if adaptive and not fixed_doc and policy!="fixed":
        if (not scored_adaptive and (not second or functional)) or record is not None:
            raise ValueError("unexpected adaptive configuration")
        k = cmd.index("--spec-fixed")
        del cmd[k:k+(2 if policy=="nocopy" else 4)]
    if record is not None:
        if arm not in ("audit","linearaudit") or record.exists() or record.parent!=LAB/"mtptraces":
            raise ValueError("unexpected record target")
        cmd.extend(["--route-record",str(record)])
    env = {k:v for k,v in os.environ.items() if not k.startswith(("M5_","ENGINE_"))}
    if profile_doc or variant in ("costbins","w2clock"):
        env["M5_TIME_FORKS"]="1"
    if (pre_side or pre_trace) and variant not in ("prefside","prefcheck"):
        raise ValueError("unexpected prefill settings")
    if variant=="prefcheck" and functional:
        env["M5_PREF_SCORE"]="1"
    if halves:
        env["M5_HALVES"]="1"
    if pre_side:
        env["M5_PREF_SIDE"]="1"
    if pre_trace:
        env["M5_PREF_TRACE"]="1"
    if partial:
        if variant not in ("w2cli","w2target","w2clock","w2gate"):
            raise ValueError("unexpected partial mode")
        env["M5_W2_CLI"]="1"
    if weighted:
        if variant not in ("costdoc","costbins"):
            raise ValueError("unexpected layer cost")
        env["M5_LAYER_COST"]="1"
    if load4:
        if variant!="load4" or blocks!=16:
            raise ValueError("unexpected four-load mode")
        env["M5_PILOT_LOAD4"]="1"
    if variant=="load4":
        if blocks not in (16,32):
            raise ValueError(blocks)
    elif blocks not in (64,128) and not (variant=="gridoc" and blocks==32):
        raise ValueError(blocks)
    env["M5_FORK_FETCH_BLOCKS"] = str(blocks)
    if keep and arm not in ("keep","dockeep","doccombo","eoscombo"):
        raise ValueError("unexpected retention test")
    if keep:
        env["M5_PILOT_KEEP"]="1"
    log = LAB/"mtptraces"/f"{mode}-{arm}-{time.time_ns()}.log"
    peak,out,rc = guarded_cli(cmd,env,log,owner,mode,limit,telemetry=telemetry)
    status = log.read_text(errors="replace")
    if variant in ("costdoc","costbins") and f"weighted layer cost {int(weighted)}\n" not in status:
        raise ValueError(f"unverified layer cost {log}")
    if variant=="load4" and f"load4 verified {int(load4)}\n" not in status:
        raise ValueError(f"unverified GPU copy {log}")
    if variant in ("gridoc","load4") and f"side grid {blocks}\n" not in status:
        raise ValueError(f"unverified grid {log}")
    if policy is not None:
        fixed,copy = {"auto":(-1,3),"nocopy":(-1,0),"fixed":(1,0)}[policy]
        if f"policy fixed={fixed} copy={copy}\n" not in status:
            raise ValueError(f"unverified policy {log}")
    if arm in ("keep","dockeep","doccombo","eoscombo"):
        scale = (16 if small else 32) if keep else 0
        if f"pilot retention {scale}\n" not in status:
            raise ValueError(f"unverified retention {log}")
    ids = re.findall(rb"greedy: ([0-9,]+)",out)
    times = re.findall(r"resident (\d+) ([\d.]+) ([\d.]+)",status)
    counts = re.findall(r"experts, by the card: (\d+) chosen, (\d+) brought",status)
    if rc or not len(ids)==len(times)==len(counts)==(11 if functional else 16) or f"{slots*29} of the 14848 experts" not in status:
        raise ValueError(f"failed resident run {log} {rc} {len(ids)} {len(times)} {len(counts)}")
    rows = []
    keys = KEYS
    if second:
        if not adaptive and arm not in ("secondbase","secondlinear","widebase","widelinear","onepass","chunk","keep","maxchunk"):
            raise ValueError("unexpected panel")
        keys = "dispatch_en breadth_sv dispatch_de breadth_fr dispatch_es breadth_zh dispatch_ja breadth_ar".split()
        if arm in ("widebase","widelinear","onepass","keep"):
            keys = "code ferry routes sv tools code255 ferry256 sv257".split()
        if arm in ("chunk","maxchunk"):
            keys = "code385 ferry511 routes512 sv513 tools767 code768 ferry1024 sv1280".split()
    keys = (["code","tool","sv",*json.loads(Path("bench/m5_stream_transfer_ids.json").read_bytes())]
            if functional else keys*2)
    if adaptive:
        if not functional:
            keys = KEYS+keys[:8]
        if arm in ("docs","dockeep","doctail","docbase","doccombo"):
            panel = "costdoc" if variant in ("costdoc","costbins","prefcheck") else "docs"
            keys = [r["task"] for r in json.loads(Path(f"bench/m5_stream_{panel}_manifest.json").read_bytes())]
            if len(set(keys))!=16:
                raise ValueError("invalid docs panel")
        decisions = re.findall(r"m5: spec: (\d+) rounds, (\d+) words .*?windows of 1, 2, 4: (\d+), (\d+), (\d+); the copy (\d+) rounds, (\d+) words; (\d+) drafts; (\d+) rounds paused",status)
        if len(decisions)!=len(keys):
            raise ValueError("missing adaptive counters")
    if variant not in ("costdoc","costbins","prefcheck") and arm in ("keep","docbase","doccombo"):
        prior = json.loads(Path("bench/m5_stream_cuda_onepass16_0.json" if arm=="keep" else "bench/m5_stream_cuda_docs16_0.json").read_bytes())["rows"]
        for output,ref in zip(ids,prior,strict=True):
            if hashlib.sha256(b",".join(output.split(b",")[:ref["generated"]])).hexdigest()!=ref["output_sha256"]:
                raise ValueError(f"retention prefix drift {log}")
    for i,key in enumerate(keys):
        digest = hashlib.sha256(ids[i]).hexdigest()
        seq,ttft,decode = times[i]
        chosen,misses = map(int,counts[i])
        generated = ids[i].count(b",")+1
        if not second and not functional:
            ref = json.loads(Path(f"bench/m5_stream_cuda_fixedbase_{key}.json").read_bytes())
            if digest!=ref["output_sha256"] or chosen!=ref["choices"] or generated!=ref["generated"]:
                raise ValueError(f"reference drift {i} {key} {log}")
        if (not 2<=generated<=max_tokens or int(seq)!=i or chosen<=0 or float(ttft)<=0 or float(decode)<=0):
            raise ValueError(f"resident drift {i} {key} {log}")
        if i==0 and arm in ("base","credit"):
            control = "fit16" if small else "fixedtime"
            trial = 0 if arm=="base" else 1
            prev = json.loads(Path(f"bench/m5_stream_cuda_{control}_{key}_{trial}.json").read_bytes())
            if misses!=prev["misses"]:
                raise ValueError("first request cache drift")
        rows.append(dict(task=key,ttft=float(ttft),decode=float(decode),generated=generated,
                         output_sha256=digest,misses=misses,choices=chosen))
        if adaptive:
            rounds,words,w1,w2,w4,copies,copied,drafts,paused = map(int,decisions[i])
            if rounds!=w1+w2+w4 or words<generated-1:
                raise ValueError("inconsistent adaptive counters")
            rows[-1].update(windows=[w1,w2,w4],drafts=drafts,paused=paused,copies=copies)
    if arm in ("dockeep","doccombo","eoscombo") or (profile_doc and profile_prefix=="bins"):
        prompt_stats = re.findall(r"prompt stats (\d+) (\d+) (\d+)",status)
        for i,(r,stats) in enumerate(zip(rows,prompt_stats,strict=True)):
            seq,misses,choices = map(int,stats)
            if seq!=i or not 0<misses<r["misses"] or not misses<=choices<r["choices"]:
                raise ValueError(f"prompt stats drift {log}")
            r.update(prompt_misses=misses,prompt_choices=choices,decode_misses=r["misses"]-misses)
    if functional:
        scores = judge(keys,[list(map(int,x.split(b","))) for x in ids])
        for r,score in zip(rows,scores,strict=True):
            r.update(score)
    if split_test:
        if (f"the card chooses, places and fetches the experts itself ({slots*29} places)" not in status
                or "29 of 29 the same bytes" not in status or "14848 experts page-locked" not in status):
            raise ValueError(f"unverified GPU path {log}")
        sites=re.findall(r"^half sites (\d+) (\d+)$",status,re.M)
        if (len(sites)!=len(rows) or any(int(v)!=int(halves) for v,_ in sites)
                or (int(sites[-1][1])>0)!=halves):
            raise ValueError(f"unverified split sites {log}")
        variant=split_arm
    label = variant if variant else (profile_prefix if profile_doc else "fix")+arm if fixed_doc else arm
    return dict(arm=policy or label,blocks=blocks,slots=slots*29,peak_mib=peak,log=log.name,rows=rows,
                binary=hashlib.sha256(exe.read_bytes()).hexdigest())


def run(owner):
    result = {}
    for small in (True,False):
        tag = "resident16" if small else "residentfull"
        runs = []
        for i,arm in enumerate(("base","credit","credit","base")):
            path = Path(f"bench/m5_stream_cuda_{tag}_{i}.json")
            if not path.exists():
                row = launch(owner,arm,small)
                with path.open("x") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                    f.write("\n")
                print(tag,arm,i,row["peak_mib"],flush=True)
                time.sleep(5)
            row = json.loads(path.read_bytes())
            if row["arm"]!=arm or row["binary"]!=hashlib.sha256((LAB/f"m5_resident_{arm}.exe").read_bytes()).hexdigest():
                raise ValueError("resident build drift")
            runs.append(row)
        for arm in ("base","credit"):
            for start in (0,8):
                rows = [r for q in runs if q["arm"]==arm for r in q["rows"][start:start+8]]
                decode = sum(r["decode"] for r in rows)
                ttft = sum(r["ttft"] for r in rows)
                emitted = sum(r["generated"] for r in rows)
                result[f"{tag}_{arm}_{start}"] = dict(mean_ttft_s=ttft/len(rows),
                    decode_tps=(emitted-len(rows))/decode,request_tps=emitted/(ttft+decode),
                    misses=sum(r["misses"] for r in rows))
    return result


if __name__=="__main__":
    report = run(sys.argv[1])
    print(report)
    with Path("bench/m5_stream_cuda_warmcli.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
