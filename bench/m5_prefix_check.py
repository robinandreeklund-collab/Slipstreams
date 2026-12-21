"""Verify token prefixes across different response budgets without logging generated text."""
import json,re,runpy
from pathlib import Path
api=runpy.run_path('bench/m5_e2e.py')
require=api['require']

def reference(base):
    r=next(r for r in map(json.loads,(base/'21base-a.jsonl').read_text().splitlines()) if r['case']=='python')
    ev=api['events']((base/'21base-a.stderr').read_text(errors='replace'))
    return api['join'](r,ev[r['id']])

def run(root,label,base):
    old=reference(base)
    text=dict(runpy.run_path('bench/m5_revisit.py')['workloads']())['python']
    with (root/(label+'.jsonl')).open('x') as out:
        for cap in (1536,4096):
            require(not (Path('bench/results/codex-chat/interactive.flag')).exists(),'chat')
            r=api['request'](dict(messages=[dict(role='user',content=text)],reasoning_effort='low',max_tokens=cap))
            r.update(case='python',arm=label,cap=cap)
            print(json.dumps(r),file=out,flush=True)
            print(label,cap,r['finish'],r['usage']['completion_tokens'],'tokens',r['channels']['text']['chars'],'visible chars, first content ms',round(r['first_visible']) if r['first_visible'] else None,flush=True)
            if cap==1536: require(r['request_sha']==old['request_sha'],'input changed')

def analyze(root,base):
    old=reference(base)
    require(old['finish']=='length' and old['usage']['completion_tokens']==1536 and not old['first_visible'],'invalid old reference')
    results=[]
    for label in ('adaptive','fixed0'):
        log=(root/(label+'.stderr')).read_text(errors='replace')
        ev=api['events'](log)
        prefixes=dict(re.findall(r'\[serve\] (chatcmpl-\d+): prefix-ids: 1536 ([0-9a-f]{16})',log))
        rows=list(map(json.loads,(root/(label+'.jsonl')).read_text().splitlines()))
        require([r['cap'] for r in rows]==[1536,4096] and len(ev)==len(prefixes)==2,'missing cases')
        for r in rows:
            api['join'](r,ev[r['id']])
            require(not r['server']['engine']['cached'] and r['usage']['prompt_tokens']==old['usage']['prompt_tokens'],'unexpected prompt')
            require(r['server']['prefill-logits']==old['server']['prefill-logits'],'initial logits')
            require(prefixes[r['id']]==old['server']['output-ids'],'prefix differs')
            if r['cap']==1536: require(api['signature'](r)==api['signature'](old),'original result changed')
        results.append(rows)
    require(api['signature'](results[0][1])==api['signature'](results[1][1]),'long response mismatch')
    api['export'](root,results)
    print('All four 1536-token prefixes match the archived response. Full output matches between adaptive and zero drafts.')
