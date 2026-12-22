"""Local deterministic Mistral HTTP profiles. Do not retain response or prompt text."""
from pathlib import Path
import hashlib, http.client, json, statistics, math, time, sys, re

def sha(s):
    return hashlib.sha256(s.encode('utf8')).hexdigest()

def percentile(v,p):
    return sorted(v)[math.ceil(len(v)*p)-1] if v else None

def gaps(times):
    a=[b-a for a,b in zip(times,times[1:])]
    return {'p50':percentile(a,.5),'p95':percentile(a,.95),'p99':percentile(a,.99),'max':max(a,default=None)}

def cases(source):
    def ids(name):
        return [int(x) for x in (source/name).read_text().split(',') if x.strip()]
    def chat(text,n=1024,history=()):
        return dict(messages=[*history,dict(role='user',content=text)],reasoning_effort='low',max_tokens=n)
    raw=ids('http62/long.ids')
    history=[dict(role='user',content='Pick a name for a small Swedish cafe.'),dict(role='assistant',content='Fika vid sjön.')]
    yield 'cold',chat('Answer only with the number of days in a week.',256)
    yield 'swedish',chat('Förklara varför sjöar fryser uppifrån på högst tre meningar.')
    yield 'code',chat('Write a Python function to merge sorted intervals. Include two tests. Keep it concise.',1536)
    yield 'followup',chat('Skriv en kort svensk slogan för kaféet.',768,history)
    yield 'json',chat('Return only JSON with keys name, count and active for a sample product.',768)
    tool=chat('Use lookup_stock to check stock for SKU A17.',768)
    tool['tools']=[dict(type='function',function=dict(name='lookup_stock',description='Get stock count by SKU',parameters=dict(type='object',properties=dict(sku=dict(type='string')),required=['sku'])))]
    yield 'tool',tool
    for name,p in [('short',raw[:256]),('repeat',raw[:256]),('append',raw[:320]),('edit',raw[:160]+raw[176:320]),('wide',raw),('12k',ids('long/nat.ids')),('32k',ids('long/L32.ids'))]:
        yield name,dict(prompt=p,max_tokens=96)

def request(body,connection=None,*,history=None):
    body=dict(body,stream=True,temperature=0,seed=421,stream_options={'include_usage':True})
    start=time.perf_counter_ns()
    def now(): return (time.perf_counter_ns()-start)/1e6
    payload=json.dumps(body,sort_keys=True,ensure_ascii=False)
    con=connection or http.client.HTTPConnection('127.0.0.1',8298,timeout=120)
    route='/v1/chat/completions' if 'messages' in body else '/v1/completions'
    channel={k:[] for k in ['reason','text','tool']}
    times={k:[] for k in channel}
    uid=finish=usage=done=None
    frames=[]
    try:
        prepared=now()
        if connection is None: con.connect()
        connected=now()
        con.request('POST',route,payload.encode(),{'Content-Type':'application/json'})
        sent=now()
        res=con.getresponse()
        headers=now()
        if res.status!=200: raise ValueError(f'HTTP {res.status}')
        for line in res:
            stamp=now()
            if not line.strip(): continue
            if done is not None or not line.startswith(b'data: '): raise ValueError('invalid SSE envelope')
            if line.strip()==b'data: [DONE]':
                done=stamp
                continue
            ev=json.loads(line[6:])
            uid=uid or ev['id']
            if uid!=ev['id']: raise ValueError('mixed stream')
            if ev.get('usage'):
                if usage: raise ValueError('duplicate usage')
                usage=ev['usage']
            for c in ev['choices']:
                if finish is not None: raise ValueError('data after finish')
                delta=c.get('delta',{})
                finish=c.get('finish_reason')
                tools=[(t['index'],t.get('function',{})) for t in delta.get('tool_calls',[])]
                parts=dict(reason=delta.get('reasoning_content'),text=delta.get('content') or c.get('text'),tool=json.dumps(tools,sort_keys=True) if tools else '')
                if any(parts.values()): frames.append(stamp)
                for k,v in parts.items():
                    if v: channel[k].append(v); times[k].append(stamp)
        end=now()
    finally:
        if connection is None: con.close()
    if not (uid and finish and usage and done and frames): raise ValueError('incomplete stream')
    if usage['total_tokens']!=usage['prompt_tokens']+usage['completion_tokens']: raise ValueError('usage mismatch')
    visible=[t for k in ('text','tool') for t in times[k]]
    if history is not None:
        history.append(dict(role='assistant', content=''.join(channel['text'])))
    return dict(id=uid,request_sha=sha(payload),bytes_in=len(payload.encode()),usage=usage,finish=finish,
                prepared=prepared,connected=connected,sent=sent,headers=headers,first=frames[0],last=frames[-1],done=done,wall=end,
                first_visible=min(visible,default=None),frame_gaps=gaps(frames),frame_times=frames,
                channels={k:dict(hash=sha(''.join(v)),chars=sum(map(len,v)),first=times[k][0] if v else None) for k,v in channel.items()})

def run(root,source,label):
    path=root/(label+'.jsonl')
    with path.open('x') as out:
        for name,body in cases(source):
            if (root.parent/'codex-chat'/'interactive.flag').exists(): raise RuntimeError('chat reserved')
            r=request(body)
            check_fixture(name,r)
            r.update(case=name,arm=label)
            print(json.dumps(r),file=out,flush=True)
            print(label,name,r['id'],r['finish'],r['usage']['completion_tokens'],'tokens, first/visible/end ms',round(r['first']),round(r['first_visible']) if r['first_visible'] else None,round(r['wall']),flush=True)

COMBINED_ARMS=['21stock-a','21both-a','21both-b','21stock-b']
SOFT_ARMS=['21mask-a','21bits-a','21bits-b','21mask-b']
REVISIT_ARMS=['21base-a','21revisit-a','21revisit-b','21base-b']
WIDTH_ARMS=['21w128a','21w256a','21w256b','21w128b']
ARMS=['20a','21a','21b','20b']
NAMES='cold swedish code followup json tool short repeat append edit wide 12k 32k'.split()
NET='body copy json tokenizer template queue engine reply wake write'.split()

def require(ok,msg):
    if not ok: raise ValueError(msg)

def events(log):
    out={}
    def add(uid,k,v):
        row=out.setdefault(uid,{})
        require(k not in row,f'duplicate {uid} {k}')
        row[k]=v
    for line in log.splitlines():
        if line.startswith('[net] first '):
            words=line.split()[1:]
            require(len(words)%2==0,'broken net log')
            fields=dict(zip(words[::2],words[1::2]))
            uid=fields.pop('id')
            add(uid,'net',{k:float(v) for k,v in fields.items()})
        m=re.match(r'\[serve\] ((?:chat)?cmpl-\d+): (.*)',line)
        if not m: continue
        uid,body=m.groups()
        if body.startswith('e2e: '):
            data=dict(item.split('=',1) for item in body[5:].split())
            emitted=list(map(float,data.pop('emitted').rstrip(',').split(',')))
            add(uid,'emitted',emitted)
            add(uid,'engine',{k:float(v) for k,v in data.items()})
        elif body.startswith(('output-ids:','prefill-logits:')):
            add(uid,body.split(':')[0],body.split()[-1])
        elif body.startswith('fetch-stats '):
            add(uid,'fetch',{k:int(v) for k,v in re.findall(r'(\w+)=(\d+)',body)})
        elif body.startswith('ms a round:'):
            values=list(map(float,re.findall(r'-?\d+\.\d+',body)))
            require(len(values)==8,'round schema')
            add(uid,'round_ms',dict(zip('draft screen verify head sample history rest total'.split(),values)))
        elif re.match(r'\d+ rounds,',body): add(uid,'rounds',int(body.split()[0]))
    return out

def join(row,ev):
    uid=row['id']
    n,e,u,t=ev['net'],ev['engine'],row['usage'],ev['emitted']
    require(abs(n['first']-e['first'])<.002 and n['prompt']==u['prompt_tokens'],uid+' request mismatch')
    require(all(n[k]>=-.002 for k in NET),uid+' negative stage')
    require(abs(sum(n[k] for k in NET)-(n['out']-n['first']))<.03,uid+' network clock')
    require(abs(sum(e[k] for k in ('reset','read','checks','pick'))-n['engine'])<.02,uid+' engine clock')
    require(abs(n['engine']-u['ttft_ms'])<.02 and abs(t[0]-n['engine'])<.01,uid+' first token')
    require(len(t)==u['completion_tokens'] and t==sorted(t) and t[-1]<=e['engine_end']+.01,uid+' token stream')
    require(e['cached']==u['prompt_tokens_details']['cached_tokens'],uid+' cache')
    require(all(len(ev[k])==16 for k in ('output-ids','prefill-logits')),uid+' hashes')
    require(ev['fetch']['fetch_bytes']>=0 and ev['rounds']>0 and ev['round_ms']['total']>0,uid+' counters')
    row['server']=ev
    row['emission_gaps']=gaps(t)
    row['client_first_residual']=row['first']-(n['out']-n['first'])
    row['decode_MB_per_token']=ev['fetch']['fetch_bytes']/1e6/max(1,u['completion_tokens']-1)
    return row

def signature(r):
    s=r['server']
    return (r['case'],r['request_sha'],r['finish'],r['usage']['prompt_tokens'],r['usage']['completion_tokens'],
            tuple(r['channels'][k]['hash'] for k in ('text','reason','tool')),s['output-ids'],s['prefill-logits'])

# Pin UTF-8 requests across builds. Within-run equality alone misses encoding drift.
def check_fixture(case,row):
    expected={
        'swedish':'29ebb535e60cc34e8c4c1ab260d97cd94d5c063dd058590a34f0ee6a1762c5ac',
        'followup':'21d68fe64f4d7fea629c61eecac061e2db56524dfcaaad45c8eb3668ea2b30ab',
    }
    if case in expected:
        require(row['request_sha']==expected[case],'UTF-8 request changed: '+case)

def arm(root,name):
    log=(root/(name+'.stderr')).read_text(errors='replace')
    slots=re.search(r'(\d+) of the 14848 experts',log)
    require(slots and int(slots[1])=={'20':5974,'21':6264}[name[:2]],'unexpected capacity')
    ev=events(log)
    rows=[json.loads(line) for line in (root/(name+'.jsonl')).read_text().splitlines()]
    require([r['case'] for r in rows]==NAMES and all(r['arm']==name for r in rows),'missing or misplaced case')
    require(len(ev)==len(rows) and set(ev)=={r['id'] for r in rows},'request id coverage')
    for r in rows:
        check_fixture(r['case'],r)
        join(r,ev[r['id']])
    return rows

def validate(rows):
    require(len(rows)>=2 and all([r['case'] for r in rr]==NAMES for rr in rows),'missing workload')
    for group in zip(*rows,strict=True):
        require(len({signature(x) for x in group})==1,'different output: '+group[0]['case'])
        for r in group:
            case=r['case']
            # A 256-wide first batch has no snapshot after 128 tokens.
            expected={'repeat':256,'append':256,'edit':0 if r['arm'].startswith('21w256') else 128}.get(case,0)
            require(r['server']['engine']['cached']==expected,'unexpected cache '+case)
            if case in NAMES[:6]:
                require(r['finish']==('tool_calls' if case=='tool' else 'stop') and r['first_visible'] is not None,case+' no complete response')
            else:
                require(r['usage']['completion_tokens']==96 and r['finish']=='length','raw cap')
    for arm_rows in rows:
        a,b=arm_rows[6:8]
        require(signature(a)[1:]==signature(b)[1:],'warm cache changed reply')


def export(root,rows):
    import csv
    table=[]
    for group in rows:
        for r in group:
            s=r['server']
            e,n,u=s['engine'],s['net'],r['usage']
            out=dict(arm=r['arm'],case=r['case'],id=r['id'],finish=r['finish'],prompt=u['prompt_tokens'],cached=int(e['cached']),
                     generated=u['completion_tokens'],reason_chars=r['channels']['reason']['chars'],
                     text_chars=r['channels']['text']['chars'],tool_chars=r['channels']['tool']['chars'],
                     encode_ms=r['prepared'],connect_ms=r['connected']-r['prepared'],send_ms=r['sent']-r['connected'],
                     headers_ms=r['headers'],first_payload_ms=r['first'],first_content_or_tool_ms=r['first_visible'],
                     last_payload_ms=r['last'],done_ms=r['done'],total_ms=r['wall'],
                     client_residual_after_send_ms=r['client_first_residual']-r['sent'],
                     decode_ms=u['decode_ms'],tok_s=u['tokens_per_second'],rounds=s['rounds'],
                     fetch_MB_per_decode_token=r['decode_MB_per_token'])
            for k in NET: out['net_'+k+'_ms']=n[k]
            for k in ('reset','read','checks','pick','engine_end'): out['engine_'+k+'_ms']=e[k]
            for k,v in s['round_ms'].items(): out['round_'+k+'_ms']=v
            for key in ('emission_gaps','frame_gaps'):
                for stat,v in r[key].items(): out[key+'_'+stat+'_ms']=v
            table.append(out)
    with (root/'requests.csv').open('w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)

def analyze(root):
    meta=[json.loads(line) for line in (root/'measurements.jsonl').read_text().splitlines()]
    labels=WIDTH_ARMS if meta and meta[0]['arm']==WIDTH_ARMS[0] else ARMS
    if meta and meta[0]['arm']==REVISIT_ARMS[0]:
        labels=REVISIT_ARMS
        for m in meta:
            flags=['--fetch-stats']+(['--revisit-experts'] if 'revisit' in m['arm'] else [])
            require(m['flags']==flags,'wrong revisit flag')
    if meta and meta[0]['arm']==SOFT_ARMS[0]:
        labels=SOFT_ARMS
        for m in meta:
            flags=['--fetch-stats']+(['--soft-bits'] if 'bits' in m['arm'] else [])
            require(m['flags']==flags,'wrong sparse softmax flags')
    if meta and meta[0]['arm']==COMBINED_ARMS[0]:
        labels=COMBINED_ARMS
        for m in meta:
            flags=['--fetch-stats']+(['--soft-bits','--mix-group'] if 'both' in m['arm'] else [])
            require(m['flags']==flags,'wrong combined attention flags')
    if labels==WIDTH_ARMS:
        for m in meta:
            require(m['flags']==['--fetch-stats','--batch-max',m['arm'][3:6]],'wrong batch flags')
    require([m['arm'] for m in meta]==labels and max(m['peak'] for m in meta)<=31300,'arms or memory')
    rows=[arm(root,n) for n in labels]
    validate(rows)
    print('52 exact responses including 24 completed chats/tools; 28 fixed-length raw controls.')
    print('case, base/candidate first payload, first text or tool, end (ms), engine emission p95 per request (ms)')
    for group in zip(*rows):
        def pair(fn):
            vals=[fn(r) for r in group]
            return '%.1f/%.1f'%((vals[0]+vals[3])/2,(vals[1]+vals[2])/2)
        print(group[0]['case'],pair(lambda r:r['first']),pair(lambda r:r['first_visible']),pair(lambda r:r['wall']),pair(lambda r:r['emission_gaps']['p95']))
    for name,i,j in [('chat',1,6),('cache',6,10),('long',10,13),('warm suite',1,13)]:
        def total(rr): return sum(r['wall'] for r in rr[i:j])
        a,b,c,z=map(total,rows)
        print(name,'wall ms %.1f -> %.1f, forward %+.2f%% reverse %+.2f%% total %+.2f%%'%((a+z)/2,(b+c)/2,100*(b/a-1),100*(c/z-1),100*((b+c)/(a+z)-1)))
    for n,rr in zip(labels,rows):
        print(n,'median setup %.2f queue %.3f wake %.3f check %.2f ms'%tuple(statistics.median(fn(r) for r in rr) for fn in (lambda r:r['connected'],lambda r:r['server']['net']['queue'],lambda r:r['server']['net']['wake'],lambda r:r['server']['engine']['checks'])))
    export(root,rows)
    (root/'timeline.json').write_text(json.dumps(rows,indent=2))

def selftest(root):
    import copy
    original=arm(root,'20a')
    def reject(f):
        try: f()
        except (ValueError, KeyError): return
        raise AssertionError('false pass')
    good=[original,copy.deepcopy(original)]
    validate(good)
    for field in ('output-ids','prefill-logits'):
        bad=copy.deepcopy(original)
        bad[1]['server'][field]='0'*16
        reject(lambda:validate([original,bad]))
    for field in ('reason','text','tool'):
        bad=copy.deepcopy(original)
        bad[1]['channels'][field]['hash']='wrong'
        reject(lambda:validate([original,bad]))
    bad=copy.deepcopy(original[0])
    bad['server']['net']['queue']=-1
    reject(lambda:join(bad,bad['server']))
    reject(lambda:validate([original,original[:-1]]))
    print('Negative tests passed')


def controls(root, source, label):
    from concurrent.futures import ThreadPoolExecutor
    import threading
    # Verify both client and engine cache hits, then isolate per-request connection costs.
    body=dict(dict(cases(source))['short'],max_tokens=12)
    live=http.client.HTTPConnection('127.0.0.1',8298,timeout=60)
    live.connect()
    previous=live.sock
    with (root/(label+'.controls')).open('x') as out:
        def save(r,k):
            r.update(case=k,arm=label)
            print(json.dumps(r),file=out,flush=True)
        try:
            save(request(body,live),'prime')
            for k in ['new','reuse','reuse','new']*4:
                r=request(body,live if k=='reuse' else None)
                require(live.sock is previous,'persistent connection closed')
                save(r,k)
        finally: live.close()
        barrier=threading.Barrier(2,timeout=5)
        def together():
            barrier.wait()
            return request(body)
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs=[pool.submit(together) for _ in range(2)]
            for j in jobs: save(j.result(),'queued')
    print(label,'connection and queue controls complete',flush=True)

def overhead(root):
    labels=['plain-a','trace-a','trace-b','plain-b']
    all_rows=[]
    connections={'new':[],'reuse':[]}
    queues=[]
    ctrl_ref=None
    for name in labels:
        rr=[json.loads(line) for line in (root/(name+'.jsonl')).read_text().splitlines()]
        require([r['case'] for r in rr]==NAMES,'case order')
        all_rows.append(rr)
        cr=[json.loads(line) for line in (root/(name+'.controls')).read_text().splitlines()]
        require(len(cr)==19,'control count')
        trace=name.startswith('trace')
        if trace:
            ev=events((root/(name+'.stderr')).read_text(errors='replace'))
            require(len(ev)==len(rr)+len(cr),'trace count')
            for r in rr+cr: join(r,ev[r['id']])
        for r in cr:
            sig=(r['request_sha'],r['finish'],r['usage']['completion_tokens'],tuple(c['hash'] for c in r['channels'].values()))
            ctrl_ref=ctrl_ref or sig
            require(sig==ctrl_ref,'control text mismatch')
            if r['case']=='prime': continue
            require(r['usage']['prompt_tokens_details']['cached_tokens']==256,'uncached control')
            if r['case']=='queued':
                if trace: queues.append(r['server']['net']['queue'])
            else:
                connections[r['case']].append(r)
    for group in zip(*all_rows,strict=True):
        require(len({(r['request_sha'],r['finish'],r['usage']['completion_tokens'],r['usage']['prompt_tokens'],tuple(c['hash'] for c in r['channels'].values())) for r in group})==1,'profile changed text '+group[0]['case'])
    validate(all_rows[1:3])
    for key in ['first','wall']:
        a,b,c,z=[sum(r[key] for r in rr[1:]) for rr in all_rows]
        print(key,'instrumentation overhead AB %+.2f%% BA %+.2f%% combined %+.2f%%'%(100*(b/a-1),100*(c/z-1),100*((b+c)/(a+z)-1)))
    for k,v in connections.items():
        print(k,len(v),'cached calls','median first/engine/wall ms',*(round(statistics.median(f(r) for r in v),3) for f in (lambda r:r['first'],lambda r:r['usage']['ttft_ms'],lambda r:r['wall'])))
    print('two clients sharing one slot, observed queue ms',queues)

if __name__=='__main__':
    (selftest if '--selftest' in sys.argv else analyze)(Path(sys.argv[1]))
