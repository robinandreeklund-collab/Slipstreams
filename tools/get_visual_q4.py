"""Fetch only the visual tensors of Qwen/Qwen4-35B-A3B (HTTP ranges) into one safetensors file with its index,
893 MB instead of the four shards they lie in: python tools/get_visual_q4.py <new folder>"""
import json, struct, sys, urllib.request, concurrent.futures as cf
from pathlib import Path
R='https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/main/'; out=Path(sys.argv[1]); out.mkdir(parents=True,exist_ok=True)
def get(name,a=None,b=None):
    h={'User-Agent':'python'};
    if a is not None: h['Range']=f'bytes={a}-{b-1}'
    for t in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(R+name,headers=h),timeout=120) as r:
                d=r.read()
            if a is None or len(d)==b-a: return d
        except OSError as e: err=e
    raise SystemExit(f'{name}: {err}')
for n in ('config.json','preprocessor_config.json','LICENSE'): (out/n).write_bytes(get(n))
w=json.loads(get('model.safetensors.index.json'))['weight_map']; want={k:v for k,v in w.items() if k.startswith('model.visual.')}
head,jobs,at={},[],0
for s in sorted(set(want.values())):
    n,=struct.unpack('<Q',get(s,0,8)); h=json.loads(get(s,8,8+n))
    for k in sorted(k for k,v in want.items() if v==s):
        a,b=h[k]['data_offsets']; head[k]={'dtype':h[k]['dtype'],'shape':h[k]['shape'],'data_offsets':[at,at+b-a]}; jobs.append((s,8+n+a,8+n+b,at)); at+=b-a
js=json.dumps(head).encode(); js+=b' '*(-len(js)%8); print(len(want),'tensors',round(at/1e6),'MB',flush=True)
f='visual.safetensors'
with open(out/f,'wb') as o:
    o.write(struct.pack('<Q',len(js))+js); base=o.tell(); o.truncate(base+at)
    with cf.ThreadPoolExecutor(8) as ex:
        for (s,a,b,p),d in zip(jobs,ex.map(lambda j:get(*j[:3]),jobs)): o.seek(base+p); o.write(d)
(out/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{k:f for k in want}})); print('done')
