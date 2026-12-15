"""The model works on its own engine: it proposes a change to one kernel, the change is built, run and timed, and what
keeps every token and is faster is committed to a branch of its own. Everything runs on this machine.

  python -I tools/selfwork.py <work tree> <packed dir> <drafter dir> <state dir> [rounds, 0: no end] [candidates a round]

One round:
  1. the engine serves the model (serve-self.exe on 127.0.0.1:8212, the chat page with it) and it is asked for one
     change to each of a few kernels. It has the kernel's source and what came of its earlier attempts, and two tools
     to search and read all of the engine's source and the notes on what has been measured;
  2. a change is search / replace blocks inside that one kernel. Device code only: no preprocessor line, no assembly
     and nothing outside the kernel's braces is accepted, so what it writes can reach no file and no network;
  3. every candidate is built; a build error goes back to the model, twice at most;
  4. the server is stopped (the card does not hold two of them) and the builds run in turn against the unchanged one:
     the same tokens on two prompts and through the drafting path, then the step's time;
  5. the best that is faster is run again, interleaved with the baseline. If it holds, a new server is built with it
     and must give the running one's replies; then it is committed to the branch and the model is served by it from
     there on. The engine that runs is never edited: a candidate is a copy of the source with its own program, and
     the server before the last change is kept as serve-self-prev.exe.
Every attempt, kept or not, goes to <state dir>/journal.jsonl: what the next prompts quote, and a record of what
worked and what did not that could be trained on. The branch is never merged or pushed from here.
All of it can be watched as it happens: http://127.0.0.1:8260/self (it stays up while the engine is down). Pause there
gives the card to the chat within seconds: the answer or the run under way is dropped and done again later. Every step is
written to <state dir>/round.json, so Continue, or a new start of this program, goes on at the step it had reached. It
starts as it was left, paused or at work; the first time it waits for Continue.
"""
import concurrent.futures as cf, ctypes, glob, json, os, queue, re, statistics as st, subprocess, sys, threading, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT, LIVE, READS = 8212, 8260, 5                           # READS: turns of reading before the model has to answer
SYSTEM = ("You are an expert CUDA engineer optimizing the inference engine that is running you, on an RTX 5090 (Blackwell, 170 SMs, "
          "32 lanes a warp). You are given one kernel. Propose exactly ONE change that makes it faster while every output bit stays "
          "identical: do not reorder floating point additions and do not change which values are written. Good directions: fewer or "
          "shorter barriers, loads issued together before any is used, less shared memory traffic, fewer shuffles, values computed "
          "once, work not done when it is not needed. The kernel's signature and its launch (blocks and threads) are fixed.\n"
          "You can read the whole engine: use search_source and read_source for the helpers the kernel calls, where it is launched "
          "and what the notes say was already measured. A few reads are enough.\n"
          "Answer with one line 'IDEA: ...' and then one or more edits, each in exactly this form, the SEARCH text copied "
          "character for character from the kernel and occurring once in it:\n"
          "<<<<<<< SEARCH\nold lines\n=======\nnew lines\n>>>>>>> REPLACE\nNo code fences and nothing after the last edit.")
# the kernels of a one-stream step, the stage each belongs to in --profile
KERNELS = [("k4_mix_up1", "gate: up and mix"), ("k4_mix_dn", "gate: norm and down product"), ("k4_emit_w", "gate: round"),
           ("k4_router", "router: choice"), ("k4_rlog", "router: logits"), ("k4_act", "experts: activation"),
           ("k4_attn_comb", "attention: softmax"), ("k4_attn_prep", "attention: prepare"), ("k4_attn_part", "attention: softmax")]
PROMPTS = ["248045,846,198,7734,1206,4838,264,2716,6160,13,248046,198,248045,74455,198", "785,6722,315,9625,374"]


ANSWER = ("Answer now: the line 'IDEA: ...', then the edits to the kernel you were given, in the SEARCH / REPLACE form. A small change "
          "you are sure keeps every bit is better than a large one.")
TOOLS = [{"type": "function", "function": {"name": "search_source", "description": "Lines of the engine's source and notes that match a regular expression, as file:line: text",
          "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]}}},
         {"type": "function", "function": {"name": "read_source", "description": "Lines of one file of the engine, at most 150 at a time",
          "parameters": {"type": "object", "properties": {"file": {"type": "string"}, "start": {"type": "integer"}, "count": {"type": "integer"}}, "required": ["file", "start"]}}}]


def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)


class Live:
    """What the page shows: a state a new reader gets whole, and every change to it after that."""
    def __init__(self, page, journal, work):
        self.work, self.lock, self.readers, self.page, self.journal = threading.Lock(), [], page, journal
        self.s = {"phase": "starting", "chat": False, "paused": work.paused(), "round": 0, "stage": "read", "active": None, "base_us": None, "tokens": 0, "secs": 0, "gpu": None, "cards": []}
        me = self
        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_GET(self):
                path = self.path.split("?")[0].rstrip("/")
                if path == "/self": return self.send(open(me.page, "rb").read(), "text/html; charset=utf-8")
                if path == "/self/status": return self.send(json.dumps({k: me.s[k] for k in ("phase", "chat", "paused")}).encode(), "application/json")
                if path == "/self/journal": return self.send(json.dumps([{k: x.get(k) for k in ("time", "round", "kernel", "stage", "idea", "verdict", "kept", "gain", "us", "base_us", "confirm", "errors", "reads", "reply")} for x in me.past()]).encode(), "application/json")
                if path != "/self/events": return self.send_error(404)
                self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.send_header("Cache-Control", "no-store"); self.end_headers()
                q = queue.Queue(20000)
                with me.lock: q.put({"all": json.loads(json.dumps(me.s))}); me.readers.append(q)
                try:
                    while True:
                        try: x = q.get(timeout=10)
                        except queue.Empty: x = None
                        self.wfile.write(b": still here\n\n" if x is None else b"data: " + json.dumps(x).encode() + b"\n\n"); self.wfile.flush()
                except OSError: pass
                finally:
                    with me.lock: me.readers.remove(q)
            def do_POST(self):
                # a page of another site cannot send this type without asking first, and is never answered
                if self.headers.get("Content-Type") != "application/json" or self.path not in ("/self/pause", "/self/continue"): return self.send_error(404)
                self.rfile.read(min(4096, int(self.headers.get("Content-Length") or 0))); me.work.pause(self.path == "/self/pause"); self.send(b"{}", "application/json")
            def send(self, b, t):
                self.send_response(200); self.send_header("Content-Type", t); self.send_header("Content-Length", str(len(b))); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(b)
        self.ratio, self.win, self.said = 3.4, [], 0.0           # characters a token, measured at every turn's end; the last second's text
        threading.Thread(target=self.card_watch, daemon=True).start()
        self.http = ThreadingHTTPServer(("127.0.0.1", LIVE), H); self.http.daemon_threads = True
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
    def card_watch(self):
        """the graphics card's own figures, every second"""
        p = subprocess.Popen(["nvidia-smi", "--query-gpu=power.draw,utilization.gpu,memory.used,memory.total,temperature.gpu", "--format=csv,noheader,nounits", "-l", "1"], stdout=subprocess.PIPE, text=True)
        for l in p.stdout:
            try: w, u, m, t, c = (float(x) for x in l.split(","))
            except ValueError: continue
            self.put(gpu={"w": w, "util": u, "mem": m, "total": t, "temp": c})
    def put(self, **kw):
        with self.lock: self.s.update(kw); self.tell({"set": kw})
    def flow(self, chars):
        """the rate as the text arrives: the last second's characters, at the characters a token seen so far"""
        t = time.time(); self.win = [x for x in self.win if t - x[0] < 1.0] + [(t, chars)]; span = t - self.win[0][0]
        if t - self.said > 0.1 and span > 0.15: self.said = t; self.tell({"rate": round(sum(c for _, c in self.win[1:]) / self.ratio / span)})
    def turn_done(self, chars, u):
        n = u["completion_tokens"]; self.win = []
        if n > 40 and chars > 100: self.ratio = 0.5 * self.ratio + 0.5 * chars / n
        self.put(tokens=self.s["tokens"] + n, secs=self.s["secs"] + n / (u.get("tokens_per_second") or 1e9))
    def cut(self, kernel, n):
        """an answer that was dropped half way: the card without it"""
        with self.lock: c = [c for c in self.s["cards"] if c["kernel"] == kernel][-1]; del c["steps"][n:]; self.tell({"cut": kernel, "n": n})
    def mark(self, kernel, **kw):
        with self.lock: [c for c in self.s["cards"] if c["kernel"] == kernel][-1].update(kw); self.tell({"mark": kernel, "with": kw})
    def past(self): return [json.loads(l) for l in open(self.journal, encoding="utf-8")] if os.path.exists(self.journal) else []
    def tell(self, x):
        for q in self.readers:
            try: q.put_nowait(x)
            except queue.Full: pass
    def set(self, **kw):
        with self.lock: self.s.update(kw); self.tell({"set": kw})
        if "phase" in kw: log(kw["phase"])
    def card(self, kernel, stage):
        with self.lock: self.s["cards"].append({"kernel": kernel, "stage": stage, "steps": []}); self.tell({"card": {"kernel": kernel, "stage": stage, "steps": []}})
    def add(self, kernel, kind, text):
        """text under a card; thinking and writing run on in the same step"""
        with self.lock:
            c = [c for c in self.s["cards"] if c["kernel"] == kernel][-1]
            if kind in ("think", "say") and c["steps"] and c["steps"][-1]["kind"] == kind: c["steps"][-1]["text"] += text
            else: c["steps"].append({"kind": kind, "text": text})
            self.tell({"kernel": kernel, "kind": kind, "text": text})


class Work:
    def __init__(self, tree, pack, drafter, state):
        self.tree, self.pack, self.drafter, self.state = tree, pack, drafter, state
        os.makedirs(state, exist_ok=True)
        self.src = os.path.join(tree, "engine", "q4.cu"); self.journal = os.path.join(state, "journal.jsonl")
        dims = open(os.path.join(pack, "dims.txt")).read().strip()
        dd = " ".join(l.strip() for l in open(os.path.join(drafter, "dims.txt")) if not l.startswith("#"))
        self.flags = dims.split() + dd.split()
        self.ckpt, self.flag = os.path.join(state, "round.json"), os.path.join(state, "at-work"); self.go = threading.Event(); self.ck = None
        if not self.paused(): self.go.set()
        self.env = dict(os.environ); self.env["PATH"] = os.path.join(os.environ["CUDA_PATH"], "bin", "x64") + ";" + self.env["PATH"]
        self.server = None; self.live = Live(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ui", "self.html"), self.journal, self)

    def past(self, kernel=None):
        if not os.path.exists(self.journal): return []
        r = [json.loads(l) for l in open(self.journal, encoding="utf-8")]
        return [x for x in r if kernel is None or x["kernel"] == kernel]

    # ---- pause and continue
    def paused(self): return not os.path.exists(self.flag)

    def pause(self, on):
        if on:
            if os.path.exists(self.flag): os.remove(self.flag)
            self.go.clear()
        else: open(self.flag, "w").close(); self.go.set()
        self.live.set(paused=on)

    def breath(self):
        """between two steps: while paused the engine is up for the chat, and the work waits here"""
        if self.go.is_set(): return
        was, down = {k: self.live.s[k] for k in ("phase", "stage", "active")}, self.server is None
        self.live.set(phase="paused: starting the engine for the chat" if down else "paused: the chat has the engine", stage="rest", active=None)
        if down: self.serve(); self.live.set(phase="paused: the chat has the engine")
        self.go.wait()
        if down: self.stop()
        self.live.set(**was)

    def save(self):
        self.ck.update({k: self.live.s[k] for k in ("cards", "tokens", "secs")})
        with self.live.lock: t = json.dumps(self.ck, ensure_ascii=False)
        open(self.ckpt + ".new", "w", encoding="utf-8").write(t); os.replace(self.ckpt + ".new", self.ckpt)

    # ---- the model
    def serve(self):
        env = dict(self.env, ENGINE_CTX="16384", ENGINE_DRAFTER=self.drafter)
        self.server = subprocess.Popen([os.path.join(self.tree, "engine", "serve-self.exe"), self.pack, "s4", "4", str(PORT)], env=env, cwd=self.tree,
                                       stdout=subprocess.DEVNULL, stderr=open(os.path.join(self.state, "server.log"), "w"))
        for _ in range(120):
            if self.server.poll() is not None: sys.exit("the server did not start: see server.log")
            try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=1); self.live.set(chat=True); return
            except OSError: time.sleep(0.5)
        sys.exit("the server does not answer")

    def stop(self):
        self.live.set(chat=False)
        if self.server: self.server.kill(); self.server.wait(); self.server = None

    def files(self):
        f = [p for x in ("*.cu", "*.cuh", "*.h") for p in glob.glob(os.path.join(self.tree, "engine", x)) if not os.path.basename(p).startswith("self_")]
        return {os.path.basename(p): p for p in f + [os.path.join(self.tree, "bench", "results", "q4-where-we-stand.txt")]}

    def tool(self, name, arg):
        """the model's reading: only the files above, by name"""
        try:
            a = json.loads(arg or "{}"); fs = self.files()
            if name == "search_source":
                r = re.compile(a["pattern"]); hit = []
                for n, p in fs.items():
                    for i, l in enumerate(open(p, encoding="utf-8", errors="replace"), 1):
                        if len(l) < 2000 and r.search(l): hit.append(f"{n}:{i}: {l.rstrip()[:180]}")
                return f"{len(hit)} lines" + (", the first 40" if len(hit) > 40 else "") + "\n" + "\n".join(hit[:40])
            if name == "read_source":
                n = os.path.basename(str(a["file"]))
                if n not in fs: return "no such file; there are: " + ", ".join(fs)
                ls = open(fs[n], encoding="utf-8", errors="replace").read().splitlines(); i = max(1, int(a["start"])); c = min(150, max(1, int(a.get("count") or 80)))
                return "\n".join(f"{i + j}: {l[:400]}" for j, l in enumerate(ls[i - 1:i - 1 + c]))[:9000] or f"the file has {len(ls)} lines"
            return "no such tool"
        except (KeyError, ValueError, TypeError, re.error) as e: return f"bad arguments: {e}"

    def ask(self, kernel, c, user):
        """one answer, with the model's reads on the way; what it writes goes to the page as it comes. c["talk"] is how far it got"""
        talk = c.setdefault("talk", {"msgs": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}], "turn": 0, "reads": [], "text": "", "used": {"completion_tokens": 0, "tokens_per_second": 0}})
        msgs, reads, used, text, turn = talk["msgs"], talk["reads"], talk["used"], talk["text"], talk["turn"] - 1
        while turn + 1 < READS + 2:
            talk.update(turn=turn + 1, used=used, text=text); self.save(); self.breath(); turn += 1; shown = len(self.live.s["cards"][-1]["steps"]) if self.live.s["cards"][-1]["kernel"] == kernel else None
            b = {"messages": msgs, "max_tokens": 7000, "reasoning_effort": "low", "stream": True, "stream_options": {"include_usage": True}}
            if turn < READS: b["tools"] = TOOLS
            q = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
            text, calls, buf, kind, t, chars, dropped = "", [], "", None, time.time(), 0, False
            def flush():
                nonlocal buf
                if buf: self.live.add(kernel, kind, buf); buf = ""
            try:
                for l in urllib.request.urlopen(q, timeout=300):
                    if not self.go.is_set(): dropped = True; break
                    if not l.startswith(b"data: {"): continue
                    d = json.loads(l[6:]); u = d.get("usage")
                    if u: self.live.turn_done(chars, u); used = {"completion_tokens": used["completion_tokens"] + u["completion_tokens"], "tokens_per_second": u.get("tokens_per_second") or 0}
                    if not d.get("choices"): continue
                    x = d["choices"][0]["delta"]; calls = x.get("tool_calls") or calls
                    for k, v in (("think", x.get("reasoning_content")), ("say", x.get("content"))):
                        if not v: continue
                        if k != kind: flush(); kind = k
                        buf += v; chars += len(v); self.live.flow(len(v))
                        if self.doing != k: self.doing = k; self.live.put(stage="think" if k == "think" else "write")
                        if k == "say": text += v
                    if time.time() - t > 0.06: flush(); t = time.time()
            except urllib.error.HTTPError as e: self.live.add(kernel, "bad", "the conversation grew too long: " + e.read().decode(errors="replace")[:200]); break
            if dropped:                                      # paused half way: this turn is done again
                if shown is not None: self.live.cut(kernel, shown)
                turn -= 1; text = talk["text"]; continue
            flush()
            if not calls or turn >= READS:
                if "<<<<<<< SEARCH" in text or turn > READS: break
                msgs += [{"role": "assistant", "content": text or "I have read enough."}, {"role": "user", "content": ANSWER}]; continue
            msgs.append({"role": "assistant", "content": text, "tool_calls": [{"id": x["id"], "type": "function", "function": x["function"]} for x in calls]})
            for x in calls:
                f = x["function"]; out = self.tool(f["name"], f["arguments"]); reads.append(f["name"] + " " + f["arguments"])
                self.doing = "read"; self.live.put(stage="read")
                self.live.add(kernel, "read", f["name"] + " " + f["arguments"] + "\n" + out); msgs.append({"role": "tool", "tool_call_id": x["id"], "content": out})
            left = READS - 1 - turn
            msgs[-1]["content"] += f"\n\n[{left} more turns of reading]" if left else "\n\n[No more reading. " + ANSWER + "]"
        c.pop("talk"); return text, used, reads

    # ---- the source
    @staticmethod
    def kernel(src, name):
        """start and end of the kernel's definition: from its template line, if any, to the closing brace"""
        m = re.search(r"(?:^template [^\n]*\n)?^__global__ void (?:__launch_bounds__\(\d+\) )?" + name + r"\(", src, re.M)
        i = src.index("{", src.index(")", m.end())); d = 0
        for j in range(i, len(src)):
            d += {"{": 1, "}": -1}.get(src[j], 0)
            if d == 0: return m.start(), i, j + 1
        raise ValueError(name)

    def edit(self, src, name, reply):
        """the source with the reply's edits, or the reason they are refused"""
        a, body, e = self.kernel(src, name); old = new = src[a:e]
        blocks = re.findall(r"<<<<<<< SEARCH\r?\n(.*?)\r?\n=======\r?\n(.*?)\r?\n?>>>>>>> REPLACE", reply, re.S)
        if not blocks: return None, "no edit in the form asked for"
        for s, r in blocks:
            if new.count(s) != 1: return None, f"a SEARCH text occurs {new.count(s)} times in the kernel, not once: {s.strip()[:80]!r}"
            new = new.replace(s, r)
        head = old[:body - a]
        code = re.sub(r"//[^\n]*|/\*.*?\*/", "", new, flags=re.S)
        if not new.startswith(head): return None, "the signature must stay as it is"
        if len(re.findall(r"^\s*#(?!pragma unroll)", code, re.M)) or re.search(r"\basm\b|__asm|__host__|_Pragma|\bimport\b", code): return None, "only device code without assembly or preprocessor lines"
        d, b = 0, code[code.index("{", code.index(")")):]
        for k, c in enumerate(b):
            d += {"{": 1, "}": -1}.get(c, 0)
            if d == 0 and b[k + 1:].strip(): return None, "the edit closes the kernel early"
        if d: return None, "the braces do not match"
        if re.sub(r"\s", "", code) == re.sub(r"\s", "", re.sub(r"//[^\n]*|/\*.*?\*/", "", old, flags=re.S)): return None, "the edit changes nothing"
        return src[:a] + new + src[e:], None

    def build(self, src, tag, main=None):
        """main: another source that includes q4.cu (the server), built around this one"""
        cu, exe = (os.path.join(self.tree, "engine", f"self_{tag}" + x) for x in (".cu", ".exe"))
        open(cu, "w", encoding="utf-8", newline="").write(src); made = [cu]
        if main:
            m = open(os.path.join(self.tree, "engine", main), encoding="utf-8", newline="").read(); inc = '#include "q4.cu"'
            if m.count(inc) != 1: return None, main + " does not include q4.cu once"
            cu = cu[:-3] + "_main.cu"; open(cu, "w", encoding="utf-8", newline="").write(m.replace(inc, f'#include "self_{tag}.cu"')); made.append(cu)
        if os.path.exists(exe): os.remove(exe)
        tmp = os.path.join(self.state, "tmp-" + tag); os.makedirs(tmp, exist_ok=True)
        vc = r'"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>nul && '
        cmd = vc + f'"{os.environ["CUDA_PATH"]}\\bin\\nvcc.exe" -O3 -std=c++17 -arch=sm_120 ' + " ".join(self.flags) + f' -I engine -o "{exe}" "{cu}"' + (" ws2_32.lib" if main else "")
        p = subprocess.run('cmd /s /c "' + cmd + '"', cwd=self.tree, env=dict(self.env, TMP=tmp, TEMP=tmp), capture_output=True, text=True, errors="replace")
        for x in (*made, exe[:-4] + ".exp", exe[:-4] + ".lib"):
            if os.path.exists(x): os.remove(x)
        if os.path.exists(exe): return exe, None
        err = [l.split("\\")[-1] for l in (p.stdout + p.stderr).splitlines() if "error" in l]
        return None, "\n".join(err[:6])[:900] or "no output"

    # ---- the trial
    def run(self, exe, prompt, new, draft=False):
        a = [exe, self.pack, "s4", "--tokens", prompt, "--new", str(new), "--ctx", "1024"]
        env = dict(self.env)
        if draft: a += ["--drafter", self.drafter, "--draft", "8"]; env["Q4_RSLOTS"] = "9"
        while True:
            self.breath(); p = subprocess.Popen(a, cwd=self.tree, env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, errors="replace"); end = time.time() + 90
            while True:
                try: out = p.communicate(timeout=0.3)[0]; break
                except subprocess.TimeoutExpired:
                    if self.go.is_set() and time.time() < end: continue
                    p.kill(); p.communicate(); out = None; break
            if out is not None: break
            if self.go.is_set(): return None, None            # it hung
        g = re.search(r"^generated:(.*)$", out, re.M); u = re.search(r"([\d.]+) us/step mean", out)
        return (g.group(1).strip() if g and p.returncode == 0 else None), (float(u.group(1)) if u else None)

    def tokens(self, exe): return [self.run(exe, p, 200)[0] for p in PROMPTS] + [self.run(exe, PROMPTS[0], 200, True)[0]]

    def replies(self):
        r = []
        for q in ("Write a Python function that merges two sorted lists.", "Explain in five sentences why the sky is blue."):
            b = {"messages": [{"role": "user", "content": q}], "max_tokens": 300, "enable_thinking": False}
            x = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
            r.append(json.load(urllib.request.urlopen(x, timeout=120))["choices"][0]["message"]["content"])
        return r

    def adopt(self, src):
        """the server built with the change, taken into use if it answers as the one before; else the old one stays"""
        now, prev = (os.path.join(self.tree, "engine", x) for x in ("serve-self.exe", "serve-self-prev.exe"))
        exe, err = self.build(src, "server", "serve_q4.cu")
        if not exe: return "the server does not build with it: " + err
        self.serve(); want = self.replies(); self.stop()
        os.replace(now, prev); os.replace(exe, now); why = None
        try: self.serve(); why = None if self.replies() == want else "the server's replies change with it"
        except (SystemExit, OSError) as e: why = f"the server does not run with it: {e}"
        self.stop()
        if why: os.replace(prev, now)
        return why

    def round(self, n, count):
        """one round, or the rest of it: every step looks at what the checkpoint has already"""
        src = open(self.src, encoding="utf-8", newline="").read().replace("\r\n", "\n"); ck = None
        if os.path.exists(self.ckpt):
            ck = json.load(open(self.ckpt, encoding="utf-8"))
            if ck["src"] != src or ck["n"] != n: ck = None    # the engine has changed under it: the round starts over
        if not ck:
            seen = {k: len(self.past(k)) for k, _ in KERNELS}; picks = sorted(KERNELS, key=lambda k: seen[k[0]])[:count]
            ck = {"n": n, "src": src, "state": {k: {"kernel": k, "stage": s, "errors": [], "tries": 0} for k, s in picks}, "want": None, "t": None, "pairs": None, "cards": [], "tokens": 0, "secs": 0}
        self.ck = ck; state = ck["state"]; file = lambda tag: os.path.join(self.tree, "engine", f"self_{tag}.exe")
        self.live.set(round=n, cards=ck["cards"], tokens=ck["tokens"], secs=ck["secs"], active=None, stage="read", phase=f"round {n}: starting the engine")
        ready = lambda c: c.get("built") and os.path.exists(file(c["kernel"]))
        with cf.ThreadPoolExecutor(4) as pool:
            base = None if os.path.exists(file("base")) and ck.get("base") else pool.submit(self.build, src, "base")
            for attempt in range(3):
                for k, c in state.items():
                    if c.get("src") or c["tries"] > attempt: continue
                    if self.server is None: self.serve()
                    a, _, e = self.kernel(src, k); old = [f"- {x['idea']}: {x['verdict']}" for x in self.past(k)][-6:]
                    q = f"The kernel (stage '{c['stage']}' of the step):\n\n{src[a:e]}\n"
                    if old: q += "\nAlready tried on this kernel, do not repeat:\n" + "\n".join(old) + "\n"
                    if c["errors"]: q += f"\nYour last answer was:\n{c['reply'][-3000:]}\n\nIt was refused: {c['errors'][-1]}\nCorrect it.\n"
                    if not attempt and "talk" not in c: self.live.card(k, c["stage"])
                    self.doing = None; self.live.put(active=k, stage="read"); self.live.mark(k, status="working")
                    self.live.set(phase=f"round {n}: the model works on {k}" + (f", try {attempt + 1}" if attempt else ""))
                    r, u, c["reads"] = self.ask(k, c, q); c["reply"] = r; c["prompt"] = q; c["tries"] = attempt + 1
                    m = re.search(r"IDEA:\s*(.+)", r); c["idea"] = (m.group(1) if m else "no idea given").strip()[:300]
                    new, why = self.edit(src, k, r)
                    log(f"  {k} try {attempt + 1}: {u['completion_tokens']} tokens, {u['tokens_per_second']:.0f} tok/s - {c['idea'][:110]}" + (f" [refused: {why[:90]}]" if why else ""))
                    self.live.mark(k, idea=c["idea"], status="refused" if why else "waiting for the build")
                    if why: c["errors"].append(why); self.live.add(k, "bad", "refused: " + why)
                    else: c["src"] = new
                    self.save()
                jobs = {k: pool.submit(self.build, c["src"], k) for k, c in state.items() if c.get("src") and not ready(c)}
                if jobs: self.live.set(phase=f"round {n}: building", stage="build", active=None)
                for k, j in jobs.items():
                    exe, err = j.result(); c = state[k]
                    if exe: c["built"] = True; self.live.add(k, "good", "it builds"); self.live.mark(k, status="built")
                    else: c.pop("src"); c["errors"].append("it does not build:\n" + err); self.live.add(k, "bad", c["errors"][-1]); self.live.mark(k, status="did not build"); log(f"  {k}: does not build: {err.splitlines()[0][:140]}")
                    self.save()
                if all(ready(c) for c in state.values()): break
            if base:
                exe, err = base.result()
                if not exe: sys.exit("the baseline does not build: " + err)
                ck["base"] = True; self.save()
        self.breath(); self.stop(); bexe = file("base")
        self.live.set(phase=f"round {n}: checking that the tokens stay the same (the chat is away while the card is used)", stage="check")
        if not ck["want"]:
            want = self.tokens(bexe)
            if None in want: sys.exit("the baseline does not run")
            ck["want"] = want; self.save()
        for k, c in state.items():
            if "same" in c: continue
            if not ready(c): c["same"] = False; c["verdict"] = "never built"; continue
            self.live.put(active=k); self.live.mark(k, status="checking its tokens"); got = self.tokens(file(k)); c["same"] = got == ck["want"]
            if c["same"]: self.live.add(k, "good", "the same tokens on all three checks"); self.live.mark(k, status="same tokens")
            else: c["verdict"] = "crashed or hung" if None in got else "changed the tokens"; self.live.add(k, "bad", c["verdict"]); self.live.mark(k, status=c["verdict"])
            self.save()
        live = [k for k, c in state.items() if c["same"]]; t = ck["t"] = ck["t"] or {k: [] for k in ["base"] + live}
        for i in range(3):
            self.live.set(phase=f"round {n}: timing {len(live)} candidates, lap {i + 1} of 3", stage="time")
            for k in t:
                if len(t[k]) > i: continue
                self.live.put(active=None if k == "base" else k); t[k].append(self.run(file(k), PROMPTS[0], 400)[1]); self.save()
                for q in live: self.live.mark(q, laps=t[q], base=t["base"], status="being timed")
        b = st.median(t["base"]); best = None; self.live.set(base_us=b)
        for k in live:
            gain = 100 * (b - st.median(t[k])) / b; state[k].update(us=t[k], base_us=t["base"], gain=gain, verdict=f"same tokens, {gain:+.2f} % speed")
            if gain > 0.4 and (best is None or gain > state[best]["gain"]): best = k
        if best:
            x, y = ck["pairs"] = ck["pairs"] or [[], []]; self.live.set(phase=f"round {n}: {best} looks faster, six more pairs to be sure", active=best)
            while len(y) < 6:
                if len(x) == len(y): x.append(self.run(bexe, PROMPTS[0], 400)[1])
                y.append(self.run(file(best), PROMPTS[0], 400)[1]); self.save(); self.live.mark(best, laps=y, base=x, status="being confirmed")
            g = 100 * (st.mean(x) - st.mean(y)) / st.mean(x); wins = sum(q < p for p, q in zip(x, y))
            keep = g > 0.3 and wins >= 5; c = state[best]; c["confirm"] = [x, y]; why = None
            if keep: self.live.set(phase=f"round {n}: {best} holds, building the server with it", stage="adopt"); why = self.adopt(c["src"]); keep = why is None
            c["verdict"] = f"same tokens, {g:+.2f} % speed over six more pairs ({wins} won), " + ("kept, and serving now" if keep else "not kept" + (": " + why if why else "")); c["kept"] = keep; c["gain"] = g
            if keep:
                nl = "\r\n" if "\r\n" in open(self.src, encoding="utf-8", newline="").read() else "\n"
                open(self.src, "w", encoding="utf-8", newline="").write(c["src"].replace("\n", nl))
                em = subprocess.run(["git", "log", "-1", "--format=%ae"], cwd=self.tree, capture_output=True, text=True).stdout.strip()
                subprocess.run(["git", "add", "engine/q4.cu"], cwd=self.tree, check=True)
                subprocess.run(["git", "-c", "user.email=" + em, "commit", "-q", "-m", f"{best}: {c['idea']}\n\nProposed by the served Qwen4 35B-A3B (tools/selfwork.py): same tokens, {g:+.2f} % over six pairs."], cwd=self.tree, check=True)
        with open(self.journal, "a", encoding="utf-8") as f:
            for k, c in state.items():
                x = {q: v for q, v in c.items() if q not in ("src", "built", "same", "tries", "talk")}; x.update(round=n, time=time.strftime("%Y-%m-%d %H:%M"))
                f.write(json.dumps(x, ensure_ascii=False) + "\n"); log(f"  {k}: {c['verdict']}")
        for k, c in state.items():
            self.live.add(k, "kept" if c.get("kept") else "verdict", c["verdict"]); self.live.mark(k, status="taken in" if c.get("kept") else "not taken in", gain=c.get("gain"), verdict=c["verdict"])
            if os.path.exists(file(k)): os.remove(file(k))
        os.remove(self.ckpt); os.remove(bexe); log(f"round {n}: baseline {b:.1f} us a step")


def leave_nothing_running():
    """this process and all it starts in one Windows job: when it ends, however it ends, they end"""
    k = ctypes.windll.kernel32; k.CreateJobObjectW.restype = k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint]; k.AssignProcessToJobObject.argtypes = [ctypes.c_void_p] * 2
    info = (ctypes.c_uint32 * 36)(); info[4] = 0x2000; j = k.CreateJobObjectW(None, None)       # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not (k.SetInformationJobObject(j, 9, info, 144) and k.AssignProcessToJobObject(j, k.GetCurrentProcess())): log("no job object: stop the engine by hand if this program is killed")


if __name__ == "__main__":
    leave_nothing_running(); w = Work(*sys.argv[1:5]); rounds, count = (int(sys.argv[5]) if len(sys.argv) > 5 else 0), (int(sys.argv[6]) if len(sys.argv) > 6 else 4); done = 0
    try:
        while True:
            w.breath(); w.round(max([x["round"] for x in w.past()], default=0) + 1, count); done += 1
            if rounds and done % rounds == 0: w.pause(True)
    finally: w.stop()
