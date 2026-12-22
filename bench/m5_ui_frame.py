"""Short offline Chrome replay of the actual chat UI. No model or GPU required."""
import hashlib
import json
import os
import secrets
import statistics
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

UI = Path(__file__).resolve().parents[1] / 'ui'
DRIVER = r"""
let trial;
async function replay() {
  const wait = async p => {
    const end = performance.now() + 3000;
    while (!p()) {
      if (performance.now() > end) throw new Error('timeout');
      await new Promise(r => setTimeout(r, 5));
    }
  };
  const rows = [];
  const paints = new PerformanceObserver(list => {
    for (const entry of list.getEntries()) {
      if (trial?.arrival && entry.identifier === trial.id && entry.renderTime >= trial.arrival && !trial.render)
        trial.render = entry.renderTime;
    }
  });
  paints.observe({type:'element', buffered:true});
  try {
    await wait(() => engine.up && folderReady);
    for (let i=0; i<16; i++) {
      turns = [];
      redraw();
      trial = {id: 'reply'+i, immediate: [false,true,true,false,true,false,false,true][i%8]};
      const t = trial;
      const observer = new MutationObserver(() => {
        if (!t.arrival || t.dom) return;
        const body = el.thread.querySelector('.turn.it.live .body.prose');
        if (!body?.textContent.includes('Svar')) return;
        t.dom = performance.now();
        requestAnimationFrame(() => requestAnimationFrame(() => { t.second = performance.now(); }));
      });
      observer.observe(el.thread,{childList:true,subtree:true,characterData:true});
      el.input.value = String(i);
      el.input.dispatchEvent(new Event('input'));
      el.send.click();
      await wait(() => !live && t.second);
      await wait(() => t.render);
      observer.disconnect();
      if (turns.at(-1)?.content !== 'Svar åäö ✓' || turns.at(-1)?.think !== 'Tänker' ||
          el.thread.querySelector('.turn.it .body.prose')?.textContent.trim() !== 'Svar åäö ✓')
        throw new Error('reply mismatch');
      rows.push(t);
    }
    await fetch('/results/SECRET', {method:'POST',body:JSON.stringify(rows)});
  } catch(e) {
    await fetch('/results/SECRET', {method:'POST',body:JSON.stringify({error:e.message, index:rows.length})});
  }
}
replay();
"""


def instrument(source, nonce):
    replacements = [
        ('    const caret = document.createElement("span");', """    if (text === "Svar") this.node.firstElementChild?.setAttribute("elementtiming", trial.id);
    const caret = document.createElement("span");"""),
        ('if (byHand || !sw.tried) swLook();', ''),
        ('if (ev.usage) live.usage = ev.usage;', """if (ev.usage) live.usage = ev.usage;
        if (ev.choices?.[0]?.delta?.content === "Svar") {
          trial.arrival = performance.now();
        }"""),
        ('        touch();\n      }\n    }', """        if (trial.immediate && !trial.flushed && !live.inThink && live.answer.trim()) {
          trial.flushed = true;
          if (raf) cancelAnimationFrame(raf);
          paint();
        } else touch();
        if (piece === "Svar") {
          const t = trial;
          requestAnimationFrame(() => {
            t.ready = bodyNode.textContent.includes("Svar");
            t.frame = performance.now();
          });
        }
      }
    }""")]
    for old, new in replacements:
        if source.count(old) != 1:
            raise RuntimeError(f'Check UI injection point {old}')
        source = source.replace(old, new)
    return (source + '\n' + DRIVER.replace('SECRET', nonce)).encode()


def run(family, source):
    nonce = secrets.token_hex(16)
    done = threading.Event()
    results = []
    assets = {'/': ('text/html', (UI/'index.html').read_bytes()),
              '/app.css': ('text/css', (UI/'app.css').read_bytes()),
              '/app.js': ('text/javascript', instrument(source, nonce)),
              '/v1/models': ('application/json', b'{"data":[{"id":"test"}]}'),
              '/v1/info': ('application/json', json.dumps(dict(family=family, context=8192)).encode())}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            if self.path not in assets:
                return self.send_error(404)
            mime, data = assets[self.path]
            self.send_response(200)
            self.send_header('Content-Type', mime + '; charset=utf-8')
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            size = int(self.headers.get('Content-Length', 0))
            if not 0 < size < 32768:
                return self.send_error(400)
            data = json.loads(self.rfile.read(size))
            if self.path == '/results/' + nonce:
                results.append(data)
                self.send_response(204)
                self.end_headers()
                done.set()
                return
            if self.path != '/v1/chat/completions':
                return self.send_error(404)
            index = int(data['messages'][-1]['content'])
            self.send_response(200)
            self.send_header('Content-Type', 'text/event-stream')
            self.end_headers()

            def send(obj):
                self.wfile.write(('data: ' + json.dumps(obj) + '\n\n').encode())
                self.wfile.flush()

            send(dict(choices=[dict(delta=dict(reasoning_content='Tänker'))]))
            time.sleep(.020 + .004 * (index // 4))
            send(dict(choices=[dict(delta=dict(content='Svar'))]))
            time.sleep(.08)
            send(dict(choices=[dict(delta=dict(content=' åäö ✓'), finish_reason='stop')]))
            send(dict(choices=[], usage=dict(prompt_tokens=10, completion_tokens=3)))
            self.wfile.write(b'data: [DONE]\n\n')

    chrome = Path(os.environ['ProgramFiles'])/'Google/Chrome/Application/chrome.exe'
    with ThreadingHTTPServer(('127.0.0.1', 0), Handler) as server, tempfile.TemporaryDirectory(
            prefix='slipstream-ui-', ignore_cleanup_errors=True) as profile:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        cmd = [str(chrome), '--headless=new', '--disable-gpu', '--disable-background-networking',
               '--disable-sync', '--disable-component-update', '--no-default-browser-check',
               '--no-first-run', '--disable-extensions', '--user-data-dir=' + profile,
               '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1',
               f'http://127.0.0.1:{server.server_port}/']
        proc = subprocess.Popen(cmd, stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            if not done.wait(timeout=12):
                raise RuntimeError('No browser results')
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=3)
            server.shutdown()
    rows = results[0]
    if not isinstance(rows, list) or len(rows) != 16:
        raise RuntimeError(rows)
    for immediate in (False, True):
        group = [r for r in rows if r['immediate'] == immediate]
        if len(group) != 8 or any(r.get('flushed', False) != immediate for r in group):
            raise RuntimeError('Invalid comparison')
        if any(not (0 <= r[k] - r['arrival'] < 1000) for r in group
               for k in ('dom', 'frame', 'render', 'second')):
            raise RuntimeError('Invalid timing')
        print('Ready at first frame', sum(r['ready'] for r in group), '/ 8')
        print(family, immediate, 'DOM, frame callback, render, second callback ms',
              *[round(statistics.median(r[k]-r['arrival'] for r in group), 2)
                for k in ('dom', 'frame', 'render', 'second')], flush=True)
    return rows


if __name__ == '__main__':
    import sys
    source = (UI/'app.js').read_bytes()
    record = dict(sha256=hashlib.sha256(source.replace(b'\r\n', b'\n')).hexdigest())
    for name in ('mistral5', 'qwen4'):
        record[name] = run(name, source.decode('utf8').replace('\r\n', '\n'))
    with Path(sys.argv[1]).open('x', encoding='utf8') as out:
        json.dump(record, out, indent=2)
        out.write('\n')
