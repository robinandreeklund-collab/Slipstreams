"""Summarize paired M5_PROFILE HTTP traces and reject changed answers."""
import json
import re
import sys
import statistics as st
from pathlib import Path

PHASES = 'embed streams gdp_in conv state gate gdp_out attn_in index choice attention attn_out shared route wait expert1 expert2 gather'.split()
ROUND = 'draft screen verify head sample history rest round'.split()

def read_arm(root, name, rows):
    log = (root / (name+'.stderr')).read_text(errors='replace')
    events = {}
    pieces = []
    summary = {}
    for line in log.splitlines():
        if line.startswith('m5: profile-piece '):
            parts = list(map(float,line.split()[5:]))
            if len(parts)!=len(PHASES): raise ValueError('incomplete GPU event list')
            pieces.append(dict(zip(PHASES,parts)))
        if line.startswith('m5: profile-route '):
            summary.update({k:float(v) for k,v in re.findall(r'(host_\w+)=([\d.]+)',line)})
        if line.startswith('m5: profile-read '):
            summary.update({k:float(v) for k,v in re.findall(r'(\w+)=([\d.]+)',line)})
            summary.update({k:sum(p[k] for p in pieces) for k in PHASES})
            pieces = []
        m = re.match(r'\[serve\] (cmpl-\d+): (.*)',line)
        if not m: continue
        ev = events.setdefault(m[1],{})
        body = m[2]
        if body.startswith('prefill-logits:'):
            ev.update(summary)
            summary = {}
            ev['initial'] = body.split()[-1]
        elif body.startswith('output-ids:'): ev['ids'] = body.split()[-1]
        elif body.startswith('fetch-stats '):
            ev['fetch_bytes'] = int(re.search(r'fetch_bytes=(\d+)',body)[1])
        elif body.startswith('fetch-layer '):
            ev.setdefault('layers',[]).append(int(re.search(r'card_fetches=(\d+)',body)[1]))
        elif body.startswith('ms a round:'):
            v = list(map(float,re.findall(r'\d+\.\d+',body)))
            if len(v)!=8: raise ValueError('round schema')
            ev.update(dict(zip(ROUND,v)))
        elif re.match(r'\d+ prompt tokens,',body): ev['prompt_tokens']=int(body.split()[0])
    measured = [e for e in events.values() if 'prompt_tokens' in e]
    if len(measured)!=len(rows): raise ValueError('missing server records')
    out = {}
    for r,e in zip(rows,measured):
        if e['prompt_tokens']!=r['usage']['prompt_tokens']: raise ValueError('request order')
        key = (r['prompt'],r['repeat'])
        if key in out: raise ValueError('duplicate')
        e.update(ttft=r['ttft_s']*1000,decode=r['usage']['decode_ms'],count=r['usage']['completion_tokens'],sha=r['sha256'],finish=r['finish'])
        if name=='profile' and e['prompt_tokens']>=384 and e.get('tokens')!=e['prompt_tokens']: raise ValueError('missing read profile')
        out[key]=e
    return out

def main(root):
    rows = [json.loads(x) for x in (root/'measurements.jsonl').read_text().splitlines()]
    a,b = [read_arm(root,n,[r for r in rows if r['case']==n]) for n in ('base','profile')]
    if not a or len(rows)!=2*len(a) or a.keys()!=b.keys(): raise ValueError('unpaired run')
    for key in a:
        for field in ('initial','ids','count','sha','finish','prompt_tokens'):
            if a[key][field]!=b[key][field]: raise ValueError((key,field))
    print(len(a)*2,'matched requests, warmup excluded below')
    for prompt in sorted({k[0] for k in a},key=lambda p:a[p,0]['prompt_tokens']):
        keys=[k for k in a if k[0]==prompt and k[1]>0]
        def mean(field,source=b): return st.mean(source[k][field] for k in keys)
        print(prompt,int(mean('prompt_tokens')), 'client first ms %.1f -> %.1f, decode ms %.1f -> %.1f'%(mean('ttft',a),mean('ttft'),mean('decode',a),mean('decode')))
        print('  ms/round', ' '.join('%s=%.2f'%(k,mean(k)) for k in ROUND), 'fetch MB/output %.2f'%(mean('fetch_bytes')/1e6/mean('count')))
        if 'host_submit_ms' in b[keys[0]]:
            print('  host ms sync=%.2f submit=%.2f'%(mean('host_sync_ms'),mean('host_submit_ms')))
        if 'wait' in b[keys[0]]:
            print('  prefill ms',' '.join('%s=%.1f'%(k,mean(k)) for k in ('open_ms','pieces_ms','close_ms','wait','route','state','attention')))
            print('  top GPU intervals',' '.join('%s=%.1f'%(k,mean(k)) for k in sorted(PHASES,key=mean,reverse=True)[:5]))
    (root/'phases.json').write_text(json.dumps([dict(prompt=k[0],repeat=k[1],**v) for k,v in b.items()],indent=2))
if __name__=='__main__': main(Path(sys.argv[1]))
