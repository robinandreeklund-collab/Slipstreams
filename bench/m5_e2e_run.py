"""Private loopback benchmark worker, launched under the GPU lock by m5_e2e_run.ps1."""
import hashlib
import http.client
import json
import os
from pathlib import Path
import runpy
import shutil
import socket
import subprocess
import sys
import threading
import time

PORT=8298
SOURCE=Path('../slipstream-handoff/mistral/scratch')
PACK=Path.home()/'.cache/inferensmotor/mistral5-nano-packed'

def memory():
    return int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())

def stop_reason(label, current, limit, chat_flag):
    if current <= 0:
        return f'{label}: invalid GPU memory reading {current} MiB'
    if current > limit:
        return f'{label}: GPU memory {current} MiB exceeds {limit} MiB by {current-limit} MiB'
    if chat_flag.exists():
        return f'{label}: GPU reserved for interactive chat'
    return None

def main():
    mode,folder,exe,base,owner,*options=sys.argv[1:]
    variant=options[0].lower() if options else 'standard'
    cache_loan=variant in ('extraloan','matchedextraloan')
    depth_pair = variant in ('matcheddepth13','matcheddepth12','matchedgate','matchedfp8three','matchedhistorychat')
    combined_chat=depth_pair or variant in ('matchedslotchat','matchedchat','matchedvisible','matchedfork','matchedforkslot','matchedforkdepth','matchedforkgate','matchedforkfp8','matchedforkhistory','matchedblocks','matchedblocksfixed')
    if combined_chat:
        if (depth_pair or variant in ('matchedslotchat','matchedforkslot','matchedforkdepth','matchedforkgate','matchedforkfp8','matchedforkhistory')) and mode.removesuffix('rev')!='widelimit':
            raise ValueError('Slot chat comparison requires widelimit or widelimitrev')
        if variant in ('matchedfork','matchedforkslot','matchedforkdepth','matchedforkgate','matchedforkfp8','matchedforkhistory','matchedblocks','matchedblocksfixed') and mode.removesuffix('rev') not in ('wideturn','widelimit'):
            raise ValueError('Fork and block tests need wideturn or widelimit')
        if mode.removesuffix('rev') not in ('branchchat','wideturn','widelimit'):
            raise ValueError('matchedChat needs a multi-turn chat workload')
    elif cache_loan:
        if mode not in ('widehalf','widehalfauto'):
            raise ValueError('Cache loan comparison requires widehalf or widehalfauto')
    elif variant!='standard' and (mode!='vram' or variant not in ('matchedone','matchedonereverse','matchedone384','matchedone384reverse','matchedpause384','matchedpause384reverse','matchedslot384fixed','matchedslot384fixedreverse','matchedslot384','matchedslot384reverse','matchedslot384release','matchedslot384releasereverse','matchedslot384history','matchedslot384historyreverse','half','halfreverse','matched','matchedreverse','matchedloan','matchedloanreverse','matchedloan384','matchedloan384reverse','matchedloan384fixed','matchedloan384fixedreverse')):
        raise ValueError('Invalid VRAM comparison')
    compare_gdp=variant!='standard' and not (cache_loan or combined_chat)
    lock=Path('../slipstream-handoff/engine/tools/gpu-lock.sh')
    who=subprocess.check_output(['C:/Program Files/Git/bin/bash.exe',str(lock),'who'],text=True)
    if who.splitlines()[0]!=owner or not owner.startswith('codex-e2e-'): raise RuntimeError('GPU lock required')
    ROOT=Path(folder).resolve()
    binary=Path(exe).resolve()
    reference=Path(base).resolve()
    RESULTS=ROOT/'measurements.jsonl'
    if any(ROOT.iterdir()): raise FileExistsError(ROOT)
    api=runpy.run_path('bench/m5_e2e.py')
    ui=runpy.run_path('bench/m5_browser.py')
    if mode=='prefix': prefix=runpy.run_path('bench/m5_prefix_check.py')
    if mode=='holdout': holdout=runpy.run_path('bench/m5_revisit.py')
    if mode in ('longcache','combinedcache'): longcache=runpy.run_path('bench/m5_long_cache.py')
    edge = mode if mode in ('tailedge','tailvalidate','tailswitch') else None
    if mode=='tailswitchauto': edge='tailswitch'
    decode = bool(edge) or mode == 'taildecode'
    sweep = decode or mode == 'tailwidth'
    fixed = (sweep and mode!='tailswitchauto') or mode in ('widecheck','widechain','wideodd','wideedit','widebranch','wideedge','widepieces','widecap','widehalf','tailfixed','bonusfixed','bonusfixedrev')
    adaptive = mode == 'tailadaptive'
    long75 = mode == 'tail512'
    medium = mode if mode in ('tailmedium','tailstage','tailpause','tailcost','tailfork','taillayers','tailbonus') else None
    if mode in ('tailreplay','tailbonuscheck'): medium='taillayers'
    if mode in ('tailpauserev','tailcostrev','tailbonusrev'): medium=mode[:-3]
    mixed = mode in ('bonusmix','bonusmixrev','bonusfixed','bonusfixedrev')
    if mixed: medium='bonusmix'
    if mode in ('shortanchor','anchorcross','longedit','widecheck','widechain','wideauto','wideodd','wideoddauto','wideedit','wideeditauto','widebranch','widebranchauto','wideedge','wideedgeauto','widepieces','widepiecesauto','widecap','widecapauto','widehalf','widehalfauto'): medium=mode
    if mode in ('anchorchat','anchorchatrev','anchordeep','anchordeeprev','wideturn','wideturnrev','widelimit','widelimitrev','editchat','editchatrev','branchchat','branchchatrev'): medium=mode.removesuffix('rev')
    chat75 = mode == 'tailchat75'
    tail = sweep or fixed or adaptive or chat75 or long75 or medium or mode == 'tailvisible'
    dual_profile = tail or mode == 'vram'
    if dual_profile: vram=runpy.run_path('bench/m5_vram.py')
    labels={'vram':['full-a','16-a','16-b','full-b'],'combined':api['COMBINED_ARMS'],'combinedcache':api['COMBINED_ARMS'],'longcache':api['SOFT_ARMS'],'softbits':api['SOFT_ARMS'],'prefix':['adaptive','fixed0'],'holdout':api['REVISIT_ARMS'],'revisit':api['REVISIT_ARMS'],'width':api['WIDTH_ARMS'],'capacity':api['ARMS'],'overhead':['plain-a','trace-a','trace-b','plain-b'],'browser':['21ui']}['vram' if dual_profile else mode]
    if variant.endswith('reverse'): labels.reverse()
    if mode=='longedit': labels=['full-cold','16-cold','16-a','full-a']
    if medium in ('anchorchat','anchordeep','anchorcross'):
        labels=['full-cold','16-cold','16-a','full-a','full-b','16-b']
        if mode.endswith('rev'): labels.reverse()
    if mode in ('branchchatrev','editchatrev','widelimitrev','wideturnrev','widehalfauto','widecapauto','widepiecesauto','wideedgeauto','widebranchauto','wideeditauto','wideoddauto','wideauto','tailvalidate','tailswitchauto','tail512','tailpauserev','tailcostrev','tailbonusrev','bonusmixrev','bonusfixedrev'): labels.reverse()
    if mode=='browser': ui['fixture'](ROOT,SOURCE)
    shutil.copyfile(SOURCE.parent/'ref/use.bin',ROOT/'use.bin')
    paths=[binary,ROOT/'use.bin',Path('ui/app.js'),Path('bench/m5_e2e.py'),Path('bench/m5_browser.py'),Path('bench/m5_e2e_run.py')]
    if mode in ('longcache','combinedcache'): paths.append(Path('bench/m5_long_cache.py'))
    if mode=='prefix': paths.extend([Path('bench/m5_prefix_check.py'),Path('bench/m5_revisit.py')])
    if mode=='holdout': paths.append(Path('bench/m5_revisit.py'))
    if mode=='vram': paths.extend(SOURCE.parent/'prompts'/(case+'.ids') for case in ('conv','prose','struct','L32'))
    if variant.startswith(('matchedone384','matchedpause384','matchedslot384')):
        paths.extend(SOURCE.parent/'prompts'/(case+'.ids') for case in ('L16','L64'))
    if dual_profile: paths.append(Path('bench/m5_vram.py'))
    if mode in ('tailreplay','tailbonuscheck'): paths.append(Path('bench/m5_decode_replay.py'))
    if sweep or mode in ('shortanchor','anchorcross','longedit','widecheck','widechain','wideauto','wideodd','wideoddauto','wideedit','wideeditauto','widebranch','widebranchauto','wideedge','wideedgeauto','widepieces','widepiecesauto','widecap','widecapauto','widehalf','widehalfauto'): paths.append(SOURCE.parent/'prompts/L32.ids')
    elif tail and medium not in ('wideturn','widelimit','editchat','branchchat'): paths.append(vram['tail_questions'](fixed or adaptive or chat75,medium))
    meta=dict(mode=mode,variant=variant,sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
              git=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
              gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version','--format=csv,noheader'],text=True).strip())
    meta['profile_routes'] = mode == 'vram' and os.getenv('M5_PROFILE_ROUTES') == '1'
    if os.getenv('M5_PROFILE_HISTORY') == '1':
        if not meta['profile_routes']:
            raise ValueError('History verification requires M5_PROFILE_ROUTES=1')
        meta['history_low'] = 232
    if meta['profile_routes'] and not variant.startswith('matchedone384'):
        raise ValueError('Expert route profiling requires matchedOne384 or its reverse')
    meta['profile_windows'] = variant=='matchedforkhistory' or (mode == 'vram' and os.getenv('M5_PROFILE_WINDOWS') == '1')
    history_pair = variant.startswith('matchedslot384history')
    if history_pair and meta['profile_windows']:
        raise ValueError('History timing requires unprofiled runs')
    release_pair = variant.startswith('matchedslot384release') or variant=='matchedslotchat'
    if release_pair and (not reference.is_file() or meta['profile_windows']):
        raise ValueError('Pass -Reference with the standard server and disable window profiling')
    if mixed or release_pair:
        meta['reference_sha256']=hashlib.sha256(reference.read_bytes()).hexdigest()
        if meta['reference_sha256']==meta['sha256'][binary.name]:
            raise ValueError('Expected distinct standard and experiment builds')
    if adaptive:
        vram['check_fixed_reference'](reference, meta)
        meta['fixed_run'] = reference.name
    (ROOT/'manifest.json').write_text(json.dumps(meta,indent=2))
    pending=list(labels)
    retries={}
    while pending:
        label=pending.pop(0)
        cap=label[:2] if mode=='capacity' else '21'
        flags=[] if label.startswith('plain') else ['--fetch-stats']
        if mode in ('combined','combinedcache') and 'both' in label: flags.extend(['--soft-bits','--mix-group'])
        if mode in ('softbits','longcache') and 'bits' in label: flags.append('--soft-bits')
        if mode in ('revisit','holdout') and 'revisit' in label: flags.append('--revisit-experts')
        if mode=='prefix' and label=='fixed0': flags.extend(['--spec-fixed','0','--copy-min','0'])
        if mode=='width':
            flags.extend(['--batch-max',label[3:6]])
            if label.startswith('21w256'): print('256-row candidate loses the 128-token edit checkpoint',flush=True)
        with socket.socket() as probe:
            probe.bind(('127.0.0.1', PORT))
        wait_start = time.monotonic()
        waited = []
        last_wait_report = wait_start
        while True:
            if (ROOT.parent/'codex-chat'/'interactive.flag').exists(): raise RuntimeError('Chat reserved')
            current = memory()
            if current<=0: raise RuntimeError('Invalid VRAM')
            if current < 2700:
                break
            waited.append(current)
            elapsed = time.monotonic() - wait_start
            if elapsed - (last_wait_report - wait_start) >= 30:
                print(f'{label}: waiting for GPU memory below 2700 MiB; current={current} MiB elapsed={elapsed:.0f}s', flush=True)
                last_wait_report = time.monotonic()
            if elapsed >= 180:
                raise TimeoutError(f'GPU memory remained at {current} MiB after waiting 3 minutes')
            time.sleep(2)
        peak = [0]
        stop = threading.Event()
        exceeded = threading.Event()
        monitor_error = []
        environment = dict({k:v for k,v in os.environ.items() if not k.startswith('M5_')}, ENGINE_CTX='32800', ENGINE_MEMFLOOR='2600')
        environment.update(M5_LOGIT_CHECK='1',M5_ROUTE_EARLY='1',M5_SINGLE_BUFFER='1',M5_SELECT_MAX='4096')
        environment.update(M5_PROFILE='host',ENGINE_STAMPS='1',M5_REPEAT_CACHE='1',M5_APPEND_CACHE='1',M5_PREFIX_ANCHOR='1',M5_BRANCH_CACHE='1',M5_TWO_ANCHORS='1')
        if mode=='prefix':
            environment.update(M5_PROFILE='short',M5_PREFIX_CHECK='1536')
            for k in ('M5_REPEAT_CACHE','M5_APPEND_CACHE','M5_PREFIX_ANCHOR','M5_BRANCH_CACHE','M5_TWO_ANCHORS'): environment.pop(k,None)
        if mode=='holdout': environment['M5_PROFILE']='short'
        if label.startswith('plain'):
            for key in ('M5_PROFILE','M5_LOGIT_CHECK','ENGINE_STAMPS'): environment.pop(key,None)
        limit=31300
        cache_args=['--expert-cache-gb',cap]
        if dual_profile:
            total=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.total','--format=csv,noheader,nounits'],text=True))
            limit=16384 if label.startswith('16-') else 31300
            environment,flags=vram['settings'](total,limit)
            if meta['profile_routes']:
                flags.append('--fetch-layers')
                if meta.get('history_low') and label.startswith('16-'):
                    environment['M5_DECODE_BONUS']=str(meta['history_low'])
                environment['M5_TRACE_DECODE_PATH']=str((ROOT/label).resolve())
            if meta['profile_windows']:
                environment['M5_PROFILE_WINDOWS']='1'
            cache_args=[]
            if compare_gdp:
                cache_args=['--expert-cache-gb',vram['tail_budget'](label,variant)]
                if variant.startswith('matchedslot384'):
                    if release_pair or history_pair:
                        flags.remove('--fetch-stats')
                    if history_pair:
                        environment['M5_DECODE_BONUS']={'16-a':'116','16-b':'232'}.get(label,'0')
                    else:
                        enabled = label == '16-b' if release_pair else label.endswith('-b')
                        environment['M5_DECODE_BONUS']='116' if enabled else '0'
                    if variant.startswith('matchedslot384fixed'):
                        flags.extend(['--spec-fixed','1','--copy-min','0'])
                        environment['M5_DRAFT_CHECK']='1'
                elif variant.startswith('matchedpause384'):
                    flags.extend(['--mtp-pause-rounds','16' if label.endswith('-b') else '64'])
                elif not variant.startswith('matchedone'):
                    environment['M5_TRACE_LOANS']='1'
                if variant.startswith('matchedloan384fixed'):
                    flags.extend(['--spec-fixed','1','--copy-min','0'])
                    environment['M5_DRAFT_CHECK']='1'
                if not (release_pair or history_pair) and variant.startswith(('matchedloan384','matchedone384','matchedpause384','matchedslot384')):
                    environment['ENGINE_STAMPS']='1'
                if label.endswith('-b'):
                    if variant.startswith('matchedone'):
                        flags.extend(['--spec-fixed','1','--copy-min','0'])
                    elif variant.startswith('matchedloan'):
                        environment['M5_EXTRA_LOAN']='1'
                    elif not variant.startswith(('matchedpause384','matchedslot384')):
                        environment.update(M5_GQ_CAP='1',M5_GQ_HALF='1')
            if (mixed or mode in ('tailbonuscheck','tailbonus','tailbonusrev')) and label.endswith('-b'):
                environment['M5_DECODE_BONUS']='348'
            if mode in ('tailreplay','tailbonuscheck') and label.endswith('-b'):
                environment['M5_TRACE_DECODE_PATH']=str((ROOT/label).resolve())
            if medium in ('tailstage','tailpause','tailcost','tailfork','taillayers','tailbonus'): environment['M5_PROFILE_VISIBLE']='1'
            if tail:
                if combined_chat:
                    cache_args=vram['matched_chat'](environment,label,medium,variant)
                    if depth_pair or variant=='matchedslotchat':
                        flags.remove('--fetch-stats')
                        environment.pop('ENGINE_STAMPS')
                        environment.pop('M5_PROFILE')
                        enabled = label.startswith('16-') if depth_pair else label=='16-b'
                        environment['M5_DECODE_BONUS']='116' if enabled else '0'
                        if variant=='matchedhistorychat':
                            environment['M5_VISIBLE_GATE']='1'
                            if label=='16-b':
                                environment['M5_DECODE_BONUS']='232'
                        elif variant=='matchedfp8three':
                            environment['M5_VISIBLE_GATE']='1'
                            if label.endswith('-b'):
                                flags.append('--fp8-three')
                        elif variant=='matchedgate':
                            environment['M5_VISIBLE_GATE']='1' if label.endswith('-b') else '0'
                        elif depth_pair:
                            depth = variant[-1] if label.endswith('-b') else '1'
                            flags.extend(['--spec-fixed',depth,'--copy-min','0'])
                    elif variant in ('matchedforkdepth','matchedforkgate','matchedforkfp8','matchedforkhistory'):
                        if variant=='matchedforkhistory':
                            environment.update(M5_VISIBLE_GATE='1', M5_PROFILE_WINDOWS='1')
                        elif variant=='matchedforkfp8':
                            environment['M5_DRAFT_CHECK']='1'
                            if label.endswith('-b'):
                                flags.append('--fp8-three')
                            flags.extend(['--spec-fixed','2','--copy-min','0'])
                        elif variant=='matchedforkgate':
                            environment['M5_VISIBLE_GATE']='1' if label.endswith('-b') else '0'
                        else:
                            flags.extend(['--spec-fixed','3' if label.endswith('-b') else '1','--copy-min','0'])
                        environment.update(M5_PROFILE_VISIBLE='1', M5_TIME_FORKS='1',
                                           M5_DECODE_BONUS='116' if label.startswith('16-') else '0')
                        if variant=='matchedforkhistory' and label=='16-b':
                            environment['M5_DECODE_BONUS']='232'
                    elif variant=='matchedforkslot':
                        # Instrument both sides. Full VRAM is the unchanged LRU control.
                        environment.update(M5_PROFILE_VISIBLE='1', M5_TIME_FORKS='1',
                                           M5_DECODE_BONUS='116' if label=='16-b' else '0')
                    elif variant=='matchedfork':
                        # Both arms have the same cache and visible-token counters.
                        environment.update(M5_PROFILE_VISIBLE='1',M5_TIME_FORKS='1' if label.endswith('-b') else '0')
                    elif variant in ('matchedblocks','matchedblocksfixed'):
                        if variant=='matchedblocksfixed':
                            flags.extend(['--spec-fixed','1','--copy-min','0'])
                        environment.update(M5_PROFILE_VISIBLE='1',M5_FORK_FETCH_BLOCKS='64' if label.endswith('-b') else '128')
                    elif variant=='matchedvisible':
                        environment['M5_PROFILE_VISIBLE']='1'
                else:
                    cache_args=vram['tail_settings'](environment,flags,label,fixed,adaptive,edge,chat75 or long75 or medium)
                if cache_loan:
                    cache_args=['--expert-cache-gb',vram['tail_budget'](label,variant)]
                    # Use the same GDP settings in both arms. Only vary the loan.
                    environment['M5_GQ_HALF']='1'
                    if label.endswith('-b'):
                        environment['M5_EXTRA_LOAN']='1'
            print(f'{label} VRAM limit {limit} MiB, reserve {environment["ENGINE_MEMFLOOR"]} MB',flush=True)
        environment['M5_UI_DIR']=str((ROOT/'ui' if mode=='browser' else Path('ui')).resolve())
        with (ROOT / f'{label}.stdout').open('w') as stdout, (ROOT / f'{label}.stderr').open('w') as stderr:
            launched=time.perf_counter()
            server_binary = reference if (mixed or release_pair) and label.endswith('-a') else binary
            server = subprocess.Popen([str(server_binary), str(PACK), str(PORT), '--expert-use', str(ROOT/'use.bin'), '--use-fixed', '--spec', *cache_args, *flags], env=environment, stdout=stdout, stderr=stderr)
            def watch():
                try:
                    with (ROOT / f'{label}.memory.csv').open('w') as log:
                        log.write(f'# waited_before_start_s={time.monotonic() - wait_start:.1f} prior_samples={waited}\n')
                        while not stop.is_set():
                            fields=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu,clocks.sm,clocks.mem,power.draw,temperature.gpu','--format=csv,noheader,nounits'],text=True).strip()
                            current=int(fields.split(',')[0])
                            peak[0] = max(peak[0], current)
                            log.write(f'{time.time()},{fields}\n')
                            log.flush()
                            reason = stop_reason(label, current, limit, ROOT.parent/'codex-chat'/'interactive.flag')
                            if reason:
                                monitor_error.append(reason)
                                exceeded.set()
                                server.terminate()
                                return
                            stop.wait(.25 if dual_profile else 1)
                except Exception as error:
                    monitor_error.append(repr(error))
                    exceeded.set()
                    if server.poll() is None:
                        server.terminate()
            monitor = threading.Thread(target=watch)
            monitor.start()
            try:
                for attempt in range(120):
                    if server.poll() is not None:
                        raise RuntimeError(f'Server exited: {label}')
                    try:
                        with socket.create_connection(('127.0.0.1', PORT), timeout=1):
                            break
                    except OSError:
                        time.sleep(1)
                else:
                    raise TimeoutError('Server startup')
                c=http.client.HTTPConnection('127.0.0.1', PORT,timeout=10)
                for path in ['/v1/info','/','/app.js','/app.css']:
                    c.request('GET',path)
                    response=c.getresponse()
                    content=response.read()
                    assert response.status==200 and content
                    if path=='/v1/info': assert json.loads(content)['family']=='mistral5'
                    c.close()
                ready=time.perf_counter()-launched
                print(label,'ready with UI',round(ready,2),'seconds',flush=True)
                if tail or compare_gdp:
                    try:
                        vram['check_capacity']((ROOT / f'{label}.stderr').read_text(errors='replace'),label,variant)
                    except ValueError as exc:
                        # No measured request has run yet. Retry only this server
                        # after shutdown, watchdog checks and a fresh preflight.
                        if not variant.startswith('matched') or retries.get(label,0)>=3:
                            raise
                        retries[label]=retries.get(label,0)+1
                        print(f'{label} fel cachekapacitet, nytt försök {retries[label]}/3 ({exc})',flush=True)
                        pending.insert(0,label)
                        continue
                if tail:
                    if mode in ('shortanchor','anchorcross','longedit','widecheck','widechain','wideauto','wideodd','wideoddauto','wideedit','wideeditauto','widebranch','widebranchauto','wideedge','wideedgeauto','widepieces','widepiecesauto','widecap','widecapauto','widehalf','widehalfauto'): vram['run_anchor'](ROOT,SOURCE,label,api,labels,mode)
                    elif sweep: vram['run_widths'](ROOT,SOURCE,label,api,labels,decode,edge)
                    else: vram['run_tail'](ROOT,label,api,labels,fixed,adaptive,chat75,long75,medium)
                elif mode=='vram':
                    vram['run'](ROOT,SOURCE,label,api,labels,variant)
                elif mode=='prefix': prefix['run'](ROOT,label,reference)
                elif mode in ('longcache','combinedcache'): longcache['run'](ROOT,SOURCE,label,api)
                elif mode=='holdout': holdout['run'](ROOT,label)
                elif mode=='browser':
                    ui['run'](ROOT,SOURCE,label,reference)
                else:
                    api['run'](ROOT,SOURCE,label)
                    if mode=='overhead': api['controls'](ROOT,SOURCE,label)
                if exceeded.is_set(): raise RuntimeError('GPU watchdog stopped this run')
                with RESULTS.open('a') as log:
                    print(json.dumps(dict(arm=label,ready_s=ready,peak=peak[0],limit=limit,flags=flags)),file=log)
            finally:
                if server.poll() is None:
                    server.terminate()
                server.wait(timeout=30)
                stop.set()
                monitor.join(timeout=10)
                if monitor.is_alive():
                    monitor_error.append(f'{label}: GPU monitor did not stop in 10 seconds')
                if monitor_error or exceeded.is_set():
                    raise RuntimeError('GPU watchdog: ' + '; '.join(monitor_error))
        time.sleep(3)


    if dual_profile:
        vram['summarize'](ROOT,api,labels,tail=tail,fixed=fixed,sweep=sweep,decode=decode,edge=edge,chat75=chat75,long75=long75,medium=medium,baseline=reference if adaptive else None)
        if mode in ('tailreplay','tailbonuscheck'):
            runpy.run_path('bench/m5_decode_replay.py')['replay'](ROOT,348 if mode=='tailbonuscheck' else 0)
    elif mode=='browser': ui['summarize'](ROOT)
    elif mode=='prefix': prefix['analyze'](ROOT,reference)
    elif mode in ('longcache','combinedcache'): longcache['analyze'](ROOT,api,combined=mode=='combinedcache')
    elif mode=='holdout': holdout['analyze'](ROOT)
    elif mode=='overhead': api['overhead'](ROOT)
    else: api['analyze'](ROOT)

if __name__=='__main__': main()
