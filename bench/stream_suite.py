#!/usr/bin/env python3
"""Loopback streaming benchmark that stores output digests, never response text."""
import argparse
import concurrent.futures
import hashlib
import json
import math
import statistics
import time
import urllib.request
from pathlib import Path

HOST = 'http://127.0.0.1:8298'
CASES = {
    'dialogue': 'Continue a practical conversation between a city planner and resident about a new bus route. Address access, schedule reliability, budget, a compromise, and next steps. Be specific and avoid repeating points.',
    'code': 'Write a readable Python function that merges sorted integer intervals, combining overlaps and touching ranges. Explain edge cases and show a small example and result. Keep behavior deterministic.',
    'prose': 'Write a short essay on how a coastal town can prepare for heavier rain while preserving public access to shore habitat. Discuss drainage, maintenance, budget tradeoffs, and a way to review progress over several years.',
    'document': 'Draft a practical handoff note for replacing a community center booking system. Include goals, constraints, owners, milestones, a risk register, acceptance criteria, and the next three decisions. Use concise headings.'}

def sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()

def request(name, prompt, model, limit, effort):
    body = {'model': model, 'messages': [{'role': 'user', 'content': prompt}], 'temperature': 0,
            'max_tokens': limit, 'reasoning_effort': effort, 'stream': True,
            'stream_options': {'include_usage': True}}
    req = urllib.request.Request(HOST + '/v1/chat/completions', data=json.dumps(body).encode(),
                                 headers={'Content-Type': 'application/json'})
    start = time.perf_counter(); first = visible = None
    contents, thoughts, finishes = [], [], []
    done = False
    usage = stream_id = None
    with urllib.request.urlopen(req, timeout=300) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith('data: '):
                continue
            if done: raise ValueError('data after DONE')
            if line == 'data: [DONE]':
                done = True
                continue
            event = json.loads(line[6:])
            if event.get('id') is not None:
                stream_id = stream_id or event['id']
                if event['id'] != stream_id: raise ValueError('stream ID changed')
            usage = event.get('usage') or usage
            for choice in event.get('choices', []):
                delta = choice.get('delta', {})
                thought = delta.get('reasoning_content') or delta.get('reasoning') or ''
                content = delta.get('content') or ''
                if thought: first = first or time.perf_counter(); thoughts.append(thought)
                if content:
                    first = first or time.perf_counter(); visible = visible or time.perf_counter(); contents.append(content)
                if choice.get('finish_reason') is not None: finishes.append(choice['finish_reason'])
    end = time.perf_counter()
    if not done or not usage or not stream_id or len(finishes) != 1: raise ValueError('missing DONE, usage, ID, or finish')
    text, reasoning = ''.join(contents), ''.join(thoughts)
    return {'case': name, 'input_sha256': sha(prompt), 'id': stream_id, 'model': model, 'stream_count': 1,
            'content_sha256': sha(text), 'content_chars': len(text), 'reasoning_sha256': sha(reasoning),
            'reasoning_chars': len(reasoning), 'finish': finishes[0], 'usage': usage,
            'ttft_reasoning_s': first-start if first else None, 'first_visible_s': visible-start if visible else None,
            'wall_s': end-start}

def sig(r):
    return tuple(r[k] for k in ('input_sha256','content_sha256','content_chars','reasoning_sha256','reasoning_chars','finish')) + tuple(r['usage'].get(k) for k in ('prompt_tokens','completion_tokens','total_tokens'))

def check_baseline(rows, baseline):
    refs = {(r['case'],r['run']):r for r in baseline}
    keys = {(r['case'],r['run']) for r in rows}
    if len(refs)!=len(baseline) or len(keys)!=len(rows) or keys!=set(refs):
        raise ValueError('duplicate or missing cases in comparison')
    for r in rows:
        if (r['case'],r['run']) not in refs or sig(r) != sig(refs[(r['case'],r['run'])]):
            raise ValueError(f"baseline mismatch: {r['case']} run {r['run']}")

def p95(xs): return sorted(xs)[max(0, math.ceil(.95*len(xs))-1)] if xs else None

def selftest():
    r={'case':'code','run':0,'input_sha256':'i','content_sha256':'c','content_chars':1,'reasoning_sha256':'r','reasoning_chars':1,'finish':'stop','usage':{'prompt_tokens':2,'completion_tokens':3,'total_tokens':5}}
    check_baseline([r],[dict(r)])
    bad=dict(r,reasoning_sha256='different')
    try: check_baseline([bad],[r])
    except ValueError: pass
    else: raise AssertionError('reasoning mismatch accepted')
    try: check_baseline([r],[])
    except ValueError: pass
    else: raise AssertionError('missing baseline arm accepted')
    try: check_baseline([r],[r,r])
    except ValueError: pass
    else: raise AssertionError('duplicate accepted')
    print('offline selftest passed')

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path); ap.add_argument('--baseline',type=Path); ap.add_argument('--model')
    ap.add_argument('--streams',type=int,choices=(1,2),default=1); ap.add_argument('--runs',type=int,default=3)
    ap.add_argument('--max-tokens',type=int,default=256); ap.add_argument('--reasoning-effort',default='low'); ap.add_argument('--selftest',action='store_true')
    a=ap.parse_args()
    if a.selftest: selftest(); return
    if not a.out or not a.model or a.runs<1 or a.max_tokens<1: ap.error('--out, --model and positive runs/token limit required')
    if a.out.exists(): ap.error('--out must be a fresh path')
    rows=[]; aggregate=0
    for run in range(a.runs):
        start=time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.streams) as pool:
            fs=[pool.submit(request,n,p,a.model,a.max_tokens,a.reasoning_effort) for n,p in CASES.items()]
            batch=[f.result() for f in fs]
        aggregate+=time.perf_counter()-start
        for r in batch: r['run']=run; r['streams']=a.streams; rows.append(r)
    first={}
    for r in rows:
        s=sig(r); r['exact_repeat']=r['case'] not in first or first[r['case']]==s; first.setdefault(r['case'],s)
    inputs={k:sha(v) for k,v in CASES.items()}
    if a.baseline:
        ref=json.loads(a.baseline.read_text(encoding='utf-8'))
        if ref.get('model')!=a.model or ref.get('case_inputs')!=inputs: ap.error('baseline model or inputs differ')
        check_baseline(rows,ref['rows'])
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps({'model':a.model,'streams':a.streams,'runs':a.runs,'case_inputs':inputs,'rows':rows,'aggregate_wall_s':aggregate},indent=2)+'\n',encoding='utf-8')
    print(f"rows={len(rows)} exact_repeats={sum(r['exact_repeat'] for r in rows)} empty_visible={sum(r['content_chars']==0 for r in rows)} truncated={sum(r['finish']=='length' for r in rows)}")
    print(f"aggregate_wall_s={aggregate:.3f} aggregate_completion_tok_s={sum(r['usage'].get('completion_tokens',0) for r in rows)/aggregate:.2f}")
    for key in ('ttft_reasoning_s','first_visible_s','wall_s'):
        vals=[1000*r[key] for r in rows if r[key] is not None]
        print(f'{key}_ms median={statistics.median(vals):.2f} p95={p95(vals):.2f}' if vals else f'{key}_ms NA')

if __name__=='__main__': main()
