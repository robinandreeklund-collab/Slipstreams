#!/usr/bin/env python3
# RESUME CHECK: a turn that goes on from a kept conversation must give the text a cold read gives.
#
# Replays recorded agentic conversations (system prompt "autonomous software engineer"), every turn of every task in
# the order they were recorded, against a server that keeps state (its own settings), and compares each turn's streamed
# text with the same request read cold: a server started with ENGINE_KEEP=0 and no drafter. Passes only with 0 turns
# that differ.
#
#   python engine/resume_check.py --traffic <dir of cNNNNN-req.bin> --model <packed dir> --tag s4 \
#       --exe engine/srvsel.exe [--env NAME=VALUE ...] [--cold-exe <exe>] [--cold-env NAME=VALUE ...] \
#       [--cold-cache cold.json] [--port 8297] [--slots 8] [--gap-ms 100] [--out live.json]
#
# The traffic directory holds one raw HTTP request per connection (cNNNNN-req.bin: headers, a blank line, the JSON body),
# as truetok's relay records it. The server runs from its own folder with $CUDA_PATH/bin/x64 on PATH; --env sets its
# environment (ENGINE_CTX, ENGINE_LONG, ENGINE_DRAFTER, ...); NAME= (empty) unsets a variable. The cold texts are read once
# and kept in --cold-cache, keyed by the request body. gap-ms: the pause between turns, as a client running its tools
# leaves one (a reply may be read ahead in it).
import argparse, hashlib, http.client, json, os, subprocess, sys, time

def split(b):
    h, _, body = b.partition(b'\r\n\r\n'); return h.decode('latin1'), body

def text(buf):
    """Every streamed string in order, tagged by kind: reasoning, content, tool name, tool arguments."""
    s = []
    for l in buf.replace(b'\r\n', b'\n').split(b'\n'):
        if not l.startswith(b'data: {'): continue
        for c in json.loads(l[6:]).get('choices', []):
            d = c.get('delta', {})
            for k in ('reasoning_content', 'content'):
                if d.get(k): s.append((k[0], d[k]))
            for t in d.get('tool_calls') or []:
                f = t.get('function', {})
                if f.get('name'): s.append(('n', f['name']))
                if f.get('arguments'): s.append(('a', f['arguments']))
    return ''.join(f'\x00{k}' + v for k, v in s)

def turns(traffic):
    """The agentic turns, in connection order, with their task (the first user message)."""
    out = []
    for f in sorted(os.listdir(traffic)):
        if not f.endswith('-req.bin'): continue
        q = open(os.path.join(traffic, f), 'rb').read()
        if q.count(b'POST ') != 1: continue
        h, body = split(q)
        try: j = json.loads(body)
        except Exception: continue
        m = j.get('messages') or []
        if 'autonomous software engineer' not in json.dumps(m[:1]): continue
        task = json.dumps(m[1:2])[:200]
        j['stream'] = True; j['temperature'] = 0
        out.append(dict(conn=f[:-8], task=task, body=json.dumps(j).encode()))
    return out

class Server:
    def __init__(self, exe, env, model, tag, slots, port, log):
        e = dict(os.environ)
        for kv in env:
            k, _, v = kv.partition('=')
            if v: e[k] = v
            else: e.pop(k, None)
        cuda = os.environ.get('CUDA_PATH')
        if cuda: e['PATH'] = os.path.join(cuda, 'bin', 'x64') + os.pathsep + e.get('PATH', '')
        exe = os.path.abspath(exe); self.port = port
        self.logf = open(log, 'wb')
        self.p = subprocess.Popen([exe, model, tag, str(slots), str(port)], cwd=os.path.dirname(exe), env=e, stdout=self.logf, stderr=subprocess.STDOUT)
        for _ in range(900):
            if self.p.poll() is not None: sys.exit(f'server exited ({self.p.returncode}); see {log}')
            try:
                c = http.client.HTTPConnection('127.0.0.1', port, timeout=2); c.request('GET', '/health'); c.getresponse().read(); c.close(); return
            except Exception: time.sleep(1)
        self.stop(); sys.exit('server did not come up')
    def ask(self, body):
        c = http.client.HTTPConnection('127.0.0.1', self.port, timeout=1800)
        c.request('POST', '/v1/chat/completions', body=body, headers={'Content-Type': 'application/json', 'Accept': 'text/event-stream'})
        r = c.getresponse(); buf = r.read(); c.close(); return text(buf)
    def stop(self):
        if self.p.poll() is None:
            self.p.terminate()
            try: self.p.wait(30)
            except subprocess.TimeoutExpired: self.p.kill(); self.p.wait()
        self.logf.close()

def key(body): return hashlib.sha256(body).hexdigest()

def main():
    a = argparse.ArgumentParser()
    a.add_argument('--traffic', required=True); a.add_argument('--model', required=True); a.add_argument('--tag', default='s4')
    a.add_argument('--exe', required=True); a.add_argument('--env', action='append', default=[])
    a.add_argument('--cold-exe'); a.add_argument('--cold-env', action='append', default=None)
    a.add_argument('--cold-cache', default='resume_check_cold.json'); a.add_argument('--out')
    a.add_argument('--port', type=int, default=8297); a.add_argument('--slots', type=int, default=8); a.add_argument('--gap-ms', type=float, default=100)
    o = a.parse_args()
    ts = turns(o.traffic)
    if not ts: sys.exit('no agentic turns found')
    tasks = []; [tasks.append(t['task']) for t in ts if t['task'] not in tasks]
    print(f'{len(ts)} turns of {len(tasks)} tasks', flush=True)
    cold = json.load(open(o.cold_cache)) if os.path.exists(o.cold_cache) else {}
    need = [t for t in ts if key(t['body']) not in cold]
    if need:
        cenv = o.cold_env if o.cold_env is not None else [kv for kv in o.env if not kv.startswith(('ENGINE_KEEP=', 'ENGINE_DRAFTER='))] + ['ENGINE_KEEP=0', 'ENGINE_DRAFTER=']
        s = Server(o.cold_exe or o.exe, cenv, o.model, o.tag, o.slots, o.port, o.cold_cache + '.log')
        try:
            for i, t in enumerate(need):
                cold[key(t['body'])] = s.ask(t['body']); print(f'cold {i + 1}/{len(need)} {t["conn"]}', flush=True)
                json.dump(cold, open(o.cold_cache, 'w'))
        finally: s.stop()
    s = Server(o.exe, o.env, o.model, o.tag, o.slots, o.port, (o.out or 'resume_check_live.json') + '.log'); live = {}; bad = []
    try:
        for t in ts:
            got = s.ask(t['body']); live[t['conn']] = got; ref = cold[key(t['body'])]
            ok = got == ref
            if not ok:
                i = next((i for i in range(min(len(got), len(ref))) if got[i] != ref[i]), min(len(got), len(ref)))
                bad.append(t['conn'])
            print(f'{t["conn"]} task {tasks.index(t["task"]) + 1} {"same" if ok else f"DIFFERS at character {i}"}', flush=True)
            time.sleep(o.gap_ms / 1e3)
    finally: s.stop()
    if o.out: json.dump(live, open(o.out, 'w'))
    print(f'{len(ts) - len(bad)}/{len(ts)} turns the same as cold' + (f'; differ: {" ".join(bad)}' if bad else ''))
    sys.exit(1 if bad else 0)

if __name__ == '__main__': main()
