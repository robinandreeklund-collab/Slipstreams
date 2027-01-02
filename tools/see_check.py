"""Pictures with a known answer against a running vk/serve.py with --vision: python tools/see_check.py <port>. Needs Pillow."""
import base64,io,json,random,sys,time,urllib.request,urllib.error
from PIL import Image,ImageDraw
U=f'http://127.0.0.1:{sys.argv[1]}/v1/chat/completions'
def uri(im): b=io.BytesIO(); im.save(b,'PNG'); return 'data:image/png;base64,'+base64.b64encode(b.getvalue()).decode()
def ask(*parts,n=120,hist=()):
    c=[{'type':'text','text':p} if isinstance(p,str) else {'type':'image_url','image_url':{'url':uri(p)}} for p in parts]
    r=urllib.request.Request(U,json.dumps({'messages':[*hist,{'role':'user','content':c}],'max_tokens':n,'enable_thinking':False}).encode(),{'Content-Type':'application/json'})
    try: d=json.loads(urllib.request.urlopen(r,timeout=100).read())
    except urllib.error.HTTPError as e: return f'HTTP {e.code} '+e.read().decode()[:120]
    return d['choices'][0]['message']['content'].strip()
def draw(size,items,bg='#101820'):
    im=Image.new('RGB',size,bg); d=ImageDraw.Draw(im)
    for x,y,t,s,c in items: d.text((x,y),t,font_size=s,fill=c)
    return im
ok=bad=0
def check(name,got,want):
    global ok,bad; good=want(got); ok+=good; bad+=not good; print('PASS' if good else 'FAIL',name,'|',got.replace('\n',' / ')[:230],f'| {time.time()-T:.0f}s',flush=True)
T=time.time(); R=random.Random(7)
base=ask('What is the capital of Sweden? Answer in one sentence.'); check('text alone',base,lambda g:'Stockholm' in g)
a=draw((448,448),[(60,180,'683',120,'white')]); b=draw((448,448),[(60,180,'417',120,'white')]); q='Which number is in the image? Only the number.'
check('683',ask(a,q),lambda g:g=='683'); check('other image, same words',ask(b,q),lambda g:g=='417'); check('first image again',ask(a,q),lambda g:g=='683')
check('two images in order',ask('First:',a,'Second:',b,'Give the first number, then the second, separated by a comma.'),lambda g:g.replace(' ','')=='683,417')
check('text after images is as before',ask('What is the capital of Sweden? Answer in one sentence.'),lambda g:g==base)
shapes=Image.new('RGB',(640,384),'white'); d=ImageDraw.Draw(shapes); d.ellipse((40,40,160,160),fill='red'); d.rectangle((460,220,600,350),fill='blue')
check('place and colour',ask(shapes,'Name each shape with its colour and corner (top left, top right, bottom left, bottom right).'),lambda g:'red' in g.lower() and 'top left' in g.lower() and 'blue' in g.lower() and 'bottom right' in g.lower())
code=[''.join(R.choice('ABCDEFGHJKLMNPRSTUVWXYZ23456789') for _ in range(6)) for _ in range(6)]
page=draw((1080,1920),[(120,220+260*i,c,s,'white') for i,(c,s) in enumerate(zip(code,(96,72,56,44,36,28)))])
g=ask(page,'Read the six codes from top to bottom, one per line, nothing else.'); check('six codes in 1080x1920, 96 to 28 px: '+' '.join(code),g,lambda g:g.split()==code)
check('follow-up',ask('How many codes were there? Only the number.',hist=[{'role':'user','content':[{'type':'image_url','image_url':{'url':uri(page)}},{'type':'text','text':'Read the codes.'}]},{'role':'assistant','content':'\n'.join(code)}]),lambda g:g in('6','Six','six'))
def raw(u):
    r=urllib.request.Request(U,json.dumps({'messages':[{'role':'user','content':[{'type':'image_url','image_url':{'url':u}}]}],'max_tokens':5}).encode(),{'Content-Type':'application/json'})
    try: return urllib.request.urlopen(r,timeout=60).read().decode()
    except urllib.error.HTTPError as e: return f'HTTP {e.code}'
check('broken image refused',raw('data:image/png;base64,AAAA'),lambda g:g=='HTTP 400'); check('web address refused',raw('https://example.com/a.png'),lambda g:g=='HTTP 400')
print(ok,'passed,',bad,'failed')
