"""Instrument a disposable copy of the chat UI, with a temporary local Chrome profile."""
import hashlib, json, os, re, secrets, shutil, subprocess, tempfile, time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
import runpy

api=runpy.run_path('bench/m5_e2e.py')

JS=r"""
async function measureUi(){
 const setup=location.hash.slice(1).split(':');
 if(setup[0]!=='e2e') return;
 const [_,port,nonce,caseName]=setup;
 const result={case:caseName};
 const until=async predicate=>{
   const deadline=performance.now()+45000;
   while(!predicate()){
     if(performance.now()>deadline)throw Error('timeout');
     await new Promise(resolve=>setTimeout(resolve,10));
   }
 };
 try{
   await until(()=>engine.up && folderReady);
   const item=TEST_CASES[caseName];
   Object.assign(cfg,{temp:0,top_p:1,top_k:0,seed:'421',max_tokens:item.max_tokens,mistralEffort:'low'});
   el.input.value=item.messages[0].content;
   el.input.dispatchEvent(new Event('input'));
   const stamp=performance.now();
   const now=()=>performance.now()-stamp;
   const frames=[];
   let last=0;
   const frame=()=>{
     const t=now();
     if(last) frames.push(t-last);
     last=t;
     if(!result.settled)requestAnimationFrame(frame);
   };
   requestAnimationFrame(frame);
   const obs=new MutationObserver(()=>{
      const body=document.querySelector('.turn.it .body.prose');
      if(!result.dom && body && body.textContent.trim() && body.getClientRects().length){
         result.dom=now();
         requestAnimationFrame(()=>requestAnimationFrame(()=>{result.afterFrame=now()}));
      }
   });
   obs.observe(el.thread,{childList:true,subtree:true,characterData:true});
   const content=[],reason=[];
   window.recordE2E=ev=>{
      result.id??=ev.id;
      const c=ev.choices?.[0],d=c?.delta;
      if(d?.reasoning_content){result.reason??=now();reason.push(d.reasoning_content);}
      if(d?.content){result.content??=now();content.push(d.content);}
      if(c?.finish_reason)result.finish=c.finish_reason;
      if(ev.usage){result.usage=ev.usage;result.usageAt=now();}
   };
   el.send.click();
   await until(()=>!live && result.usage);
   result.settled=now();
   await until(()=>result.afterFrame);
   obs.disconnect();
   const hash=async s=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',new TextEncoder().encode(s)))).map(x=>x.toString(16).padStart(2,'0')).join('');
   result.textHash=await hash(content.join(''));
   result.reasonHash=await hash(reason.join(''));
   result.savedHash=await hash(turns.at(-1).content);
   result.maxFrameGap=Math.max(0,...frames);
 }catch(e){result.error=e.name;}
 await fetch('http://127.0.0.1:'+port+'/'+nonce,{method:'POST',mode:'no-cors',body:JSON.stringify(result)});
}
measureUi();
"""
def fixture(root,source):
    out=root/'ui'
    out.mkdir()
    for name in ['index.html','app.css']: shutil.copyfile(Path('ui')/name,out/name)
    js=Path('ui/app.js').read_text('utf8')
    point='if (ev.usage) live.usage = ev.usage;'
    assert js.count(point)==1
    js=js.replace(point,'window.recordE2E?.(ev);\n        '+point)
    js=js.replace('if (byHand || !sw.tried) swLook();','if (!location.hash.startsWith("#e2e:") && (byHand || !sw.tried)) swLook();')
    data={n:b for n,b in api['cases'](source) if n in ('swedish','code')}
    (out/'app.js').write_bytes((js+'\n'+JS.replace('TEST_CASES', '('+json.dumps(data)+')')).encode())

def run(root,source,label,baseline=None):
    chrome=Path(os.environ['ProgramFiles'])/'Google/Chrome/Application/chrome.exe'
    reference={r['case']:r for r in map(json.loads,((baseline or root.parent/'codex-e2e1')/'21a.jsonl').read_text().splitlines())}
    nonce=secrets.token_hex(16)
    results=[]
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            n=int(self.headers.get('Content-Length',0))
            if self.path!='/'+nonce or not 1<=n<=8192:
                self.send_error(400)
                return
            results.append(json.loads(self.rfile.read(n)))
            self.send_response(204)
            self.end_headers()
        def log_message(self,*a): pass
    with HTTPServer(('127.0.0.1',0),Handler) as collector:
        collector.timeout=1
        for i,name in enumerate(['swedish','code','code','swedish']):
            if (root.parent/'codex-chat'/'interactive.flag').exists(): raise RuntimeError('chat')
            url=f'http://127.0.0.1:8298/#e2e:{collector.server_port}:{nonce}:{name}'
            with tempfile.TemporaryDirectory(prefix='slipstream-test-',ignore_cleanup_errors=True) as profile:
                cmd=[str(chrome),'--headless=new','--disable-gpu','--disable-background-networking','--disable-sync','--disable-component-update','--no-default-browser-check','--no-first-run','--disable-extensions','--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1','--user-data-dir='+profile,url]
                with (root/'browser.log').open('a') as log:
                    proc=subprocess.Popen(cmd,stdout=log,stderr=log,creationflags=subprocess.CREATE_NO_WINDOW)
                    try:
                        end=time.monotonic()+70
                        while len(results)<=i and time.monotonic()<end and proc.poll() is None: collector.handle_request()
                    finally:
                        if proc.poll() is None: proc.terminate()
                        proc.wait(timeout=10)
                if len(results)!=i+1: raise RuntimeError('missing browser result')
                r=results[i]
                with (root/'browser.jsonl').open('a') as f:print(json.dumps(r),file=f)
                if 'error' in r:raise RuntimeError(r)
                ref=reference[name]
                assert r['textHash']==r['savedHash']==ref['channels']['text']['hash']
                assert r['reasonHash']==ref['channels']['reason']['hash'] and r['finish']=='stop'
                print('Chrome',name,'content/DOM/second frame/settled',*[round(r[k],1) for k in ('content','dom','afterFrame','settled')],flush=True)

def summarize(root):
    rr=list(map(json.loads,(root/'browser.jsonl').read_text().splitlines()))
    assert len(rr)==4
    ev=api['events']((root/'21ui.stderr').read_text(errors='replace'))
    for r in rr:
        server=ev[r['id']]
        assert len(server['emitted'])==r['usage']['completion_tokens']
        print(r['case'],r['id'],'first visible DOM ms',round(r['dom'],1),'frame proxy after payload ms',round(r['afterFrame']-r['content'],1),'longest frame interval',round(r['maxFrameGap'],1))
