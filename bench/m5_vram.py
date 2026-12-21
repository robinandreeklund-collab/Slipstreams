"""Single-stream Mistral VRAM comparison. Invoked by the locked E2E worker."""
import json
import math
import os
import re
import statistics

def settings(total,limit):
    # card_mem counts the desktop. Reserve room for graphs allocated after the cache.
    if total < limit:
        raise ValueError(f'Cannot run {limit} MiB profile on {total} MiB')
    floor=math.ceil((total-limit+1152)*1048576/1e6)
    env={k:v for k,v in os.environ.items() if not k.startswith(('M5_','ENGINE_'))}
    env.update(ENGINE_CTX='32800',ENGINE_MEMFLOOR=str(floor),M5_LOGIT_CHECK='1',
               M5_ROUTE_EARLY='1',M5_SINGLE_BUFFER='1',M5_SELECT_MAX='8192',
               M5_STATIC_WALK='1',M5_SHARED_REDUCE='1',M5_I16_REG='1',
               M5_FIT_PIECES='1',M5_COMPACT_SCRATCH='1',M5_I16_FIXED='2',M5_GQ_FIT='1')
    if limit == 16384:
        env.update(M5_FIT_PIECES='2', M5_SELECT_MAX='16384')
    return env,['--soft-bits','--mix-group','--fetch-stats']

def run(root,source,label,api,labels):
    def ids(name):
        return [int(x) for x in (source.parent/'prompts'/(name+'.ids')).read_text().split(',') if x.strip()]
    cases=[('warm',ids('conv'),32)]+[(k,ids(k),512) for k in ('conv','prose','struct')]+[('32k',ids('L32'),64)]
    if label.endswith('-b'): cases[1:]=reversed(cases[1:])
    for index,(case,prompt,n) in enumerate(cases,1):
        if (root.parent/'codex-chat'/'interactive.flag').exists(): raise RuntimeError('Chat reserved')
        r=api['request'](dict(prompt=prompt,max_tokens=n))
        u=r['usage']
        if u['prompt_tokens']!=len(prompt) or u['prompt_tokens_details']['cached_tokens']!=0:
            raise ValueError('Prompt mismatch or cache hit')
        with (root/(label+'.jsonl')).open('a') as f:
            print(json.dumps(dict(r,case=case)),file=f)
        print(f"Fas 3/5 VRAM | Steg 3/4 HTTP {labels.index(label)*len(cases)+index}/{len(labels)*len(cases)} | {label} {case} {u['completion_tokens']} token {u['tokens_per_second']} tok/s first={r['first']:.1f} ms",flush=True)

def summarize(root,api,labels):
    def rows(name):
        return [json.loads(x) for x in (root/name).read_text().splitlines()]
    stats=rows('measurements.jsonl')
    if [x['arm'] for x in stats]!=labels: raise ValueError('Incomplete run')
    refs={};out=[]
    for arm in stats:
        label=arm['arm']
        log=(root/(label+'.stderr')).read_text(errors='replace')
        events=api['events'](log)
        cache=re.search(r'(\d+) of the (\d+) experts .*have a place on the card \(([\d.]+) GB\)',log)
        if not cache or not 0<arm['peak']<=arm['limit']: raise ValueError('Invalid VRAM data')
        results=rows(label+'.jsonl')
        if len(results)!=5 or {r['case'] for r in results}!={'warm','conv','prose','struct','32k'}: raise ValueError('Missing case')
        for r in results:
            e=events[r['id']]
            u=r['usage']
            sig=(r['request_sha'],r['finish'],u['completion_tokens'],e['output-ids'],e['prefill-logits'],
                 tuple(x['hash'] for x in r['channels'].values()))
            if refs.setdefault(r['case'],sig)!=sig: raise ValueError(f"Mismatch {label} {r['case']}")
            out.append(dict(arm=label,case=r['case'],limit=arm['limit'],peak=arm['peak'],experts=int(cache[1]),
                            cache_gb=float(cache[3]),tokens=u['completion_tokens'],speed=u['tokens_per_second'],
                            first=r['first'],wall=r['wall'],signature=sig))
    (root/'verified.json').write_text(json.dumps(out,indent=2))
    print('PASS 20/20 HTTP, matching requests, content, finish, lengths, token and initial logit digests')
    for prefix in ('full','16'):
        for case in ('conv','prose','struct','32k'):
            group=[r for r in out if r['arm'].startswith(prefix) and r['case']==case]
            print(prefix,case,'mean tok/s %.1f first %.1f ms wall %.1f ms peak %d MiB cache GB %s'%(
                *[statistics.mean(r[k] for r in group) for k in ('speed','first','wall')],
                max(r['peak'] for r in group),[r['cache_gb'] for r in group]))
