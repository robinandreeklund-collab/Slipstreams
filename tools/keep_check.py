"""A kept conversation beside plain steps: every reply must be the text the same request has when read cold.

The server is run with ENGINE_LANES=0, so a request that runs beside another goes in plain steps, and a slot that
keeps a conversation is held through them. The requests given with --alone run one at a time first (their states are
kept); then each --pair runs its first request and starts its second once the first has streamed --after chunks.
Every reply of the pairs is compared with the same request read cold (ENGINE_KEEP=0, no drafter, a server of its own).
Exit 0 only when all are the same.

A request is a JSON body, or a recorded HTTP request (its body is taken after the headers). Greedy and streamed.

    python tools/keep_check.py --exe engine/serve_q4.exe --model <packed dir> [--tag s4] [--env NAME=VALUE ...]
        --alone a.bin,b.bin --pair a.bin,c.bin --pair b.bin,d.bin [--after 40] [--port 8297]

Found with it (and fixed): keep_move kept a quarter of position 0's value block, and a held step overwrote the rest.
"""
import argparse, json, os, subprocess, sys, threading, time, http.client


def body(path):
    b = open(path, 'rb').read()
    if b.startswith(b'POST '): b = b.split(b'\r\n\r\n', 1)[1]
    j = json.loads(b); j.update(temperature=0, stream=True)
    return json.dumps(j).encode()


def text(buf):
    s = []
    for l in buf.replace(b'\r\n', b'\n').split(b'\n'):
        if not l.startswith(b'data: {'): continue
        for c in json.loads(l[6:]).get('choices', []):
            d = c.get('delta', {})
            for k in ('reasoning_content', 'content'):
                if d.get(k): s.append(k[0] + d[k])
            for t in d.get('tool_calls') or []:
                f = t.get('function', {})
                s += ['n' + f['name']] if f.get('name') else []
                s += ['a' + f['arguments']] if f.get('arguments') else []
    return '\x00'.join(s)


def ask(port, b, out, key, gate=None, after=0):
    c = http.client.HTTPConnection('127.0.0.1', port, timeout=900)
    c.request('POST', '/v1/chat/completions', body=b, headers={'Content-Type': 'application/json'})
    r = c.getresponse(); buf = b''; n = 0
    while True:
        x = r.read1(65536)
        if not x: break
        buf += x; n += x.count(b'data: {')
        if gate is not None and n >= after and not gate.is_set(): gate.set()
    if gate is not None: gate.set()
    out[key] = text(buf)


class Server:
    def __init__(self, a, extra, log):
        env = dict(os.environ)
        env['PATH'] = os.path.join(os.environ.get('CUDA_PATH', ''), 'bin', 'x64') + os.pathsep + env['PATH']
        for kv in a.env + extra:
            k, _, v = kv.partition('=')
            if v: env[k] = v
            else: env.pop(k, None)
        exe = os.path.abspath(a.exe)
        self.log = open(log, 'w')
        self.p = subprocess.Popen([exe, a.model, a.tag, str(a.slots), str(a.port)], cwd=os.path.dirname(exe), env=env, stdout=self.log, stderr=self.log)
        for _ in range(1200):
            if self.p.poll() is not None: sys.exit(f'server ended, see {log}')
            try:
                c = http.client.HTTPConnection('127.0.0.1', a.port, timeout=2); c.request('GET', '/health'); c.getresponse().read(); return
            except OSError: time.sleep(0.5)
        sys.exit('server did not start')

    def stop(self): self.p.kill(); self.p.wait(); self.log.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exe', required=True); ap.add_argument('--model', required=True); ap.add_argument('--tag', default='s4')
    ap.add_argument('--env', action='append', default=[]); ap.add_argument('--slots', type=int, default=8); ap.add_argument('--port', type=int, default=8297)
    ap.add_argument('--alone', required=True); ap.add_argument('--pair', action='append', required=True); ap.add_argument('--after', type=int, default=40)
    ap.add_argument('--logs', default='.')
    a = ap.parse_args()
    alone = a.alone.split(','); pairs = [p.split(',') for p in a.pair]
    reqs = sorted(set(alone + [x for p in pairs for x in p]))
    cold = {}
    s = Server(a, ['ENGINE_KEEP=0', 'ENGINE_DRAFTER='], os.path.join(a.logs, 'keep_check-cold.log'))
    try:
        for r in reqs: ask(a.port, body(r), cold, r)
    finally: s.stop()
    got = {}
    s = Server(a, ['ENGINE_LANES=0'], os.path.join(a.logs, 'keep_check.log'))
    try:
        for r in alone: ask(a.port, body(r), {}, r)
        for x, y in pairs:
            g = threading.Event()
            tx = threading.Thread(target=ask, args=(a.port, body(x), got, (x, y, 0), g, a.after)); tx.start(); g.wait()
            ty = threading.Thread(target=ask, args=(a.port, body(y), got, (x, y, 1))); ty.start(); tx.join(); ty.join()
    finally: s.stop()
    bad = 0
    for (x, y, i), t in sorted(got.items()):
        r = (x, y)[i]; ok = t == cold[r]; bad += not ok
        print(f"{os.path.basename(r):24s} beside {os.path.basename((x, y)[1 - i]):24s} {'same' if ok else 'DIFFERS'}")
    print(f'{len(got) - bad} of {len(got)} the same as cold')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
