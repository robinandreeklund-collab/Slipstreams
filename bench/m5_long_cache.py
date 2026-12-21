"""Adaptive MTP on cold and repeated long prompts. Called by m5_e2e_run under lock."""
import json
import statistics

def workloads(source,label):
    inputs=[('12k','long/nat.ids'),('32k','long/L32.ids')]
    if label.endswith('-b'):
        inputs.reverse()
    for name,file in inputs:
        ids=[int(x) for x in (source/file).read_text().split(',') if x.strip()]
        for i in range(4):
            yield f'{name}-{i}',dict(prompt=ids,max_tokens=192)

def run(root,source,label,api):
    with (root/(label+'.jsonl')).open('x') as out:
        for case,body in workloads(source,label):
            if (root.parent/'codex-chat/interactive.flag').exists():
                raise RuntimeError('Chat reserved')
            r=api['request'](body)
            r.update(case=case,arm=label)
            print(json.dumps(r),file=out,flush=True)
            print(label,case,r['usage']['prompt_tokens_details']['cached_tokens'],'cached, first/decode/wall ms',
                  round(r['first'],1),round(r['usage']['decode_ms'],1),round(r['wall'],1),flush=True)

def analyze(root,api,combined=False):
    check=api['require']
    labels=api['COMBINED_ARMS' if combined else 'SOFT_ARMS']
    meta=[json.loads(line) for line in (root/'measurements.jsonl').read_text().splitlines()]
    check([m['arm'] for m in meta]==labels,'ABBA order')
    refs={}
    rows=[]
    for m in meta:
        label=m['arm']
        flags=['--fetch-stats']+(['--soft-bits'] if 'bits' in label else [])
        if combined and 'both' in label: flags.extend(['--soft-bits','--mix-group'])
        check(m['flags']==flags and 0<m['peak']<=31300,'flags or VRAM')
        log=(root/(label+'.stderr')).read_text(errors='replace')
        check('6264 of the 14848 experts' in log,'capacity')
        events=api['events'](log)
        rr=[json.loads(line) for line in (root/(label+'.jsonl')).read_text().splitlines()]
        names=['12k','32k'] if label.endswith('-a') else ['32k','12k']
        check([r['case'] for r in rr]==[f'{n}-{i}' for n in names for i in range(4)],'workloads')
        check(len(events)==8 and set(events)=={r['id'] for r in rr},'event coverage')
        for r in rr:
            api['join'](r,events[r['id']])
            case=r['case']
            name,rep=case.split('-')
            n={'12k':11760,'32k':32368}[name]
            u=r['usage']
            check(r['arm']==label and u['prompt_tokens']==n and u['completion_tokens']==192 and r['finish']=='length','request')
            check(r['server']['engine']['cached']==(n if int(rep) else 0),'cache miss or stale prefix')
            sig=api['signature'](r)[1:]
            check(refs.setdefault(name,sig)==sig,'mismatch '+label+' '+case)
        rows.append(rr)
    api['export'](root,rows)
    print('32 exact requests, 24 full cache hits. Peak MiB',max(m['peak'] for m in meta))
    for name in ('12k','32k'):
        for metric,fn in [('first',lambda r:r['first']),('decode',lambda r:r['usage']['decode_ms']),
                          ('wall',lambda r:r['wall']),('rounds',lambda r:r['server']['rounds'])]:
            a,b,c,z=[statistics.mean(fn(r) for r in rr if r['case'].startswith(name) and not r['case'].endswith('-0')) for rr in rows]
            print(name,metric,'%.2f -> %.2f (%+.2f%%, forward %+.2f%% reverse %+.2f%%)'%
                  ((a+z)/2,(b+c)/2,100*((b+c)/(a+z)-1),100*(b/a-1),100*(c/z-1)))
