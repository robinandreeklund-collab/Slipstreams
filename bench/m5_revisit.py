"""Independent deterministic HTTP chat workloads for short prefill cache policy tests."""
import json
import re
import runpy
import statistics
from pathlib import Path

api=runpy.run_path('bench/m5_e2e.py')
require=api['require']

def workloads():
    items=['elm','birch','cedar','oak','fir','maple','pine','ash','alder','spruce','beech','poplar','willow','lime','walnut','pear','plum','apple','larch','rowan']
    yield 'inventory', 'Summarize this warehouse snapshot in three sentences. Identify the three largest shortages by SKU, and explain how to prioritize delivery.\nSKU,on_hand,requested,zone\n'+'\n'.join(f'{name},{(i*11)%29},{(i*13)%37},{chr(65+i%4)}' for i,name in enumerate(items))
    yield 'python', 'Review the following Python module for duplication and invalid input handling. Show a short replacement that preserves the public function names and add two focused tests.\n'+'\n'.join(f'def price_{name}(quantity, discount=0):\n    subtotal = quantity * {i+3}.50\n    return round(subtotal * (1 - discount), 2)\n' for i,name in enumerate(items[:8]))
    yield 'svenska', 'Skriv ett beslutsunderlag på svenska på högst 120 ord. Vilka åtgärder bör kommunen prioritera före hösten? Motivera med konkreta detaljer ur anteckningarna.\n'+'\n'.join(f'Möte {i+1}. {x}' for i,x in enumerate([
        'Skolans cykelställ blir fulla varje morgon. Många barn ställer cyklar mitt på gångbanan.',
        'Bussarna till stationen avgår ofta två minuter innan tåget kommer in. Tidtabellen ändras i augusti.',
        'Biblioteket har fått nya öppettider men skyltarna visar fortfarande det gamla schemat.',
        'Föräldrar efterlyser belysning vid övergångsstället. En olycka inträffade där i vintras.',
        'Föreningen erbjuder hjälp med målning av markeringar och kan ordna tio volontärer.',
        'Tekniska nämnden kan finansiera en större investering och högst två mindre åtgärder.',
        'Leveransen av nya lampor tar åtta veckor efter beställning. Cykelställ finns redan i lager.',
        'Kommunstyrelsen vill ha en avstämning i september och en lista med ansvariga personer.']))
    yield 'json', 'Convert these readings to a short incident report. Give two hypotheses and one diagnostic per hypothesis. Cite the node names and measured values.\n'+'\n'.join(json.dumps(dict(node=name,latency_ms=25+7*i%31,errors=i*i%11,region=['east','west'][i%2]),separators=(',',':')) for i,name in enumerate(items[:13]))
    yield 'prose', 'Write an editor’s note that explains what changed across the following local history accounts. Include two examples of tradeoffs, draw one conclusion and avoid speculation.\n'+' '.join(
        f'In {1970+5*i} the {name} district converted a {old} into a {new}. Neighbors welcomed the change but worried about {cost}.'
        for i,(name,old,new,cost) in enumerate(zip(items,['warehouse','station','mill','factory','theater','port','farm','market','quarry'],['school','library','museum','park','clinic','garden','trail','hall','lake'],['traffic','access','noise','funding','jobs','pollution','erosion','crowds','wildlife'])))
    yield 'logs', 'Analyze the following request log. Recommend concrete steps for investigating the highest delays. Keep your answer under 150 words.\n'+'\n'.join(f'GET /{name}/report status={200 if i%7 else 503} duration={71+i*37%310}ms retries={i%3}' for i,name in enumerate(items[:16]))

def run(root,label):
    plan=list(workloads())
    if label.endswith('b'): plan.reverse()
    plan.insert(0,('warm','Write a short two-sentence introduction to a community garden.'))
    with (root/(label+'.jsonl')).open('x') as out:
        for name,text in plan:
            require(not (root.parent/'codex-chat/interactive.flag').exists(),'chat')
            r=api['request'](dict(messages=[dict(role='user',content=text)],reasoning_effort='low',max_tokens=1536))
            r.update(case=name,arm=label)
            print(json.dumps(r),file=out,flush=True)
            print(label,name,r['usage']['prompt_tokens'],r['finish'],r['usage']['completion_tokens'],'tokens; first/visible/end ms',round(r['first']),round(r['first_visible'] or 0),round(r['wall']),flush=True)

def analyze(root):
    labels=api['REVISIT_ARMS']
    meta=list(map(json.loads,(root/'measurements.jsonl').read_text().splitlines()))
    require([m['arm'] for m in meta]==labels and max(m['peak'] for m in meta)<=31300,'arms or memory')
    groups=[]
    for label,m in zip(labels,meta):
        require(('--revisit-experts' in m['flags'])==('revisit' in label),'flags')
        log=(root/(label+'.stderr')).read_text(errors='replace')
        require('6264 of the 14848 experts' in log,'capacity')
        ev=api['events'](log)
        fetch=dict(re.findall(r'\[serve\] (chatcmpl-\d+): short-read limit=128 fetch_bytes=(\d+)',log))
        rr=list(map(json.loads,(root/(label+'.jsonl')).read_text().splitlines()))
        names=[n for n,_ in workloads()]
        if label.endswith('b'): names.reverse()
        require([r['case'] for r in rr]==['warm']+names and len(ev)==len(rr),'case coverage')
        for r in rr:
            api['join'](r,ev[r['id']])
            require(r['arm']==label and not r['server']['engine']['cached'],'arm or cache')
            n=r['usage']['prompt_tokens']
            r['inputGB']=int(fetch[r['id']])/1e9 if n<384 else None
            r['decode']=r['usage']['decode_ms']
        groups.append(sorted(rr,key=lambda r:r['case']))
    targets=[]
    for i,group in enumerate(zip(*groups,strict=True)):
        r=group[0]
        require(len({api['signature'](t) for t in group})==1,'different output: '+r['case'])
        n=r['usage']['prompt_tokens']
        if 256<=n<384: targets.append(i)
        print(r['case'],n,r['finish'],r['usage']['completion_tokens'],'tokens', 'active' if i in targets else 'control')
    require(targets,'no eligible workloads')
    api['export'](root,groups)
    for ixs,name in [([i],groups[0][i]['case']) for i in targets]+[(targets,'pooled')]:
        for k in ['inputGB','first','first_visible','decode','wall']:
            if any(g[i][k] is None for i in ixs for g in groups):continue
            a,b,c,z=[statistics.mean(g[i][k] for i in ixs) for g in groups]
            print(name,k,'%.2f -> %.2f (%+.2f%%, forward %+.2f%% reverse %+.2f%%)'%((a+z)/2,(b+c)/2,100*((b+c)/(a+z)-1),100*(b/a-1),100*(c/z-1)))
    print('Exact matches',sum(map(len,groups)),'eligible',4*len(targets),'completed',sum(r['finish']=='stop' and r['first_visible'] is not None for g in groups for r in g))
