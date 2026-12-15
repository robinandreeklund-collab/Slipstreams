"""The model works on its own engine, a session at a time: it proposes changes to the kernels, they are built, run and
timed, and what keeps every token and is faster is taken in. Everything runs on this machine.

  python -I tools/selfwork.py <work tree> <packed dir> <drafter dir> <state dir> [rounds a session] [candidates a round]

The work tree's branch is the model's line: the engine it is served by. A session
  1. checks out a branch of its own from the line, with the logs the sessions before it left (selfwork/session-NN.md);
  2. runs a fixed number of rounds. In a round the model works on several kernels at once, an answer each. It has the
     kernel's source, what came of earlier attempts, the last logs, and two tools to search and read the engine's
     source and notes. A change is search / replace blocks inside that one kernel, and device code only: no
     preprocessor line, no assembly and nothing outside the kernel's braces, so it can reach no file and no network.
     Every candidate is a copy of the source with its own program; a build error goes back to the model, twice at
     most. Then the server is stopped (the card does not hold two) and they run against the unchanged one: the same
     tokens on two prompts and through the drafting path, then the step's time. What looks faster is run six more
     times, interleaved, and what holds is committed to the session's branch;
  3. ends: the model is shown every result, decides which of the changes that held go in, and writes the log. What it
     chose is built as one engine and a server, which must give the line's tokens and replies and be faster;
  4. is merged into the line, with the changes or with the log alone, and the next session waits for Continue.
The engine that runs is never edited. The line is never merged into main or pushed from here. Every attempt goes to
<state dir>/journal.jsonl, which could be trained on.

All of it can be watched as it happens: http://127.0.0.1:8260/self (it stays up while the engine is down). Pause there
gives the card to the chat within seconds: the answer or the run under way is dropped and done again later. Every step is
written to <state dir>, so Continue, or a new start of this program, goes on at the step it had reached. It starts as it
was left, paused or at work; the first time it waits for Continue.
"""
import concurrent.futures as cf, ctypes, glob, http.client, json, os, queue, re, statistics as st, subprocess, sys, threading, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LINE, PORT, LIVE, READS = "self/35b", 8212, 8260, 5                           # READS: turns of reading before the model has to answer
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
DECIDE = ("You are the engineer of the inference engine that is running you, at the end of a work session on it. You see what was tried and measured. "
          "Decide which of the changes that held go into the engine: leave out one whose gain could be noise or that makes the code fragile. "
          "Then write the log that the next session starts from: what was tried and why it did or did not help, what that says about where the time is, "
          "and two or three concrete things to try next. Plain and short, at most 15 lines. Only state what the results show.\n"
          "Answer in exactly this form:\nKEEP: the kernels' names with commas between, or none\nLOG:\nthe log")
TOOLS = [{"type": "function", "function": {"name": "search_source", "description": "Lines of the engine's source and notes that match a regular expression, as file:line: text",
          "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]}}},
         {"type": "function", "function": {"name": "read_source", "description": "Lines of one file of the engine, at most 150 at a time",
          "parameters": {"type": "object", "properties": {"file": {"type": "string"}, "start": {"type": "integer"}, "count": {"type": "integer"}}, "required": ["file", "start"]}}}]


def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)


class Live:
    """What the page shows: a state a new reader gets whole, and every change to it after that."""
    def __init__(self, page, journal, work):
        self.work, self.lock, self.readers, self.page, self.journal = work, threading.Lock(), [], page, journal
        self.s = {"phase": "starting", "chat": False, "paused": work.paused(), "session": 0, "rounds": 0, "round": 0, "stage": "read", "active": None, "base_us": None, "tokens": 0, "secs": 0, "peak": 0, "writing": 0, "gpu": None, "cards": []}
        me = self
        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_GET(self):
                path = self.path.split("?")[0].rstrip("/")
                if path == "/self": return self.send(open(me.page, "rb").read(), "text/html; charset=utf-8")
                if path == "/self/status": return self.send(json.dumps({k: me.s[k] for k in ("phase", "chat", "paused")}).encode(), "application/json")
                if path == "/self/journal": return self.send(json.dumps([{k: x.get(k) for k in ("time", "round", "kernel", "stage", "idea", "verdict", "kept", "gain", "us", "base_us", "confirm", "errors", "reads", "reply", "session", "held")} for x in me.past()]).encode(), "application/json")
                if path == "/self/sessions": return self.send(json.dumps(me.work.sessions()).encode(), "application/json")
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
        """the rate as the text arrives, all answers together: the last second's characters, at the characters a token seen so far"""
        with self.lock:
            t = time.time(); self.s["secs"] += min(t - self.win[-1][0], 0.5) if self.win else 0    # time in which something was written
            self.win = [x for x in self.win if t - x[0] < 1.0] + [(t, chars)]; span = t - self.win[0][0]
            if t - self.said > 0.1 and span > 0.4:
                r = round(sum(c for _, c in self.win[1:]) / self.ratio / span); self.said = t; self.s["peak"] = max(self.s["peak"], r if span > 0.8 else 0)
                self.tell({"rate": r, "peak": self.s["peak"], "secs": self.s["secs"]})
    def turn_done(self, chars, u):
        n = u["completion_tokens"]
        with self.lock:
            if n > 40 and chars > 100: self.ratio = 0.8 * self.ratio + 0.2 * chars / n
            self.s["tokens"] += n; self.tell({"set": {"tokens": self.s["tokens"]}})
    def writing(self, d):
        with self.lock: self.s["writing"] += d; self.tell({"set": {"writing": self.s["writing"]}})
    def steps(self, kernel):
        with self.lock: return len([c for c in self.s["cards"] if c["kernel"] == kernel][-1]["steps"])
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
        self.ckpt, self.flag = os.path.join(state, "round.json"), os.path.join(state, "at-work"); self.go = threading.Event(); self.ck, self.mx, self.width = None, threading.RLock(), 8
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

    def breath(self, keep=False):
        """between two steps: while paused the engine is up for the chat, and the work waits here. keep: the next step wants it too"""
        if self.go.is_set(): return
        was, down = {k: self.live.s[k] for k in ("phase", "stage", "active")}, self.server is None
        self.live.set(phase="paused: starting the engine for the chat" if down else "paused: the chat has the engine", stage="rest", active=None)
        if down: self.serve(); self.live.set(phase="paused: the chat has the engine")
        self.go.wait()
        if down and not keep: self.stop()
        self.live.set(**was)

    def wait(self, fs):
        while not all(f.done() for f in fs): self.breath(); time.sleep(0.1)
        return [f.result() for f in fs]

    def save(self):
        self.ck.update({k: self.live.s[k] for k in ("cards", "tokens", "secs", "peak")})
        with self.mx:
            with self.live.lock: t = json.dumps(self.ck, ensure_ascii=False)
            open(self.ckpt + ".new", "w", encoding="utf-8").write(t); os.replace(self.ckpt + ".new", self.ckpt)

    # ---- the model
    def serve(self):
        env = dict(self.env, ENGINE_CTX="16384", ENGINE_DRAFTER=self.drafter)
        self.server = subprocess.Popen([os.path.join(self.tree, "engine", "serve-self.exe"), self.pack, "s4", str(self.width), str(PORT)], env=env, cwd=self.tree,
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
        return {os.path.basename(p): p for p in f + [os.path.join(self.tree, "bench", "results", "q4-where-we-stand.txt")] + glob.glob(os.path.join(self.tree, "selfwork", "*.md"))}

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

    def ask(self, kernel, c, user, system=SYSTEM, free=False):
        """one answer, with the model's reads on the way; what it writes goes to the page as it comes. c["talk"] is how far it got"""
        with self.mx: talk = c.setdefault("talk", {"msgs": [{"role": "system", "content": system}, {"role": "user", "content": user}], "turn": READS if free else 0, "reads": [], "text": "", "used": {"completion_tokens": 0, "tokens_per_second": 0}})
        msgs, reads, used, text, turn = talk["msgs"], talk["reads"], talk["used"], talk["text"], talk["turn"] - 1
        def now(x): self.live.mark(kernel, status=x)
        while turn + 1 < READS + 2:
            with self.mx: talk.update(turn=turn + 1, used=used, text=text); self.save()
            self.go.wait(); turn += 1; shown = self.live.steps(kernel); now("reading")
            b = {"messages": msgs, "max_tokens": 7000, "reasoning_effort": "low", "stream": True, "stream_options": {"include_usage": True}}
            if not free: b["tools"] = TOOLS                    # also when the reading is over: the engine goes on from what it has read
            q = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
            text, calls, buf, kind, t, chars, dropped = "", [], "", None, time.time(), 0, False
            def flush():
                nonlocal buf
                if buf: self.live.add(kernel, kind, buf); buf = ""
            self.live.writing(1)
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
                        if k != kind: flush(); kind = k; now("thinking" if k == "think" else "writing the change")
                        buf += v; chars += len(v); self.live.flow(len(v))
                        if k == "say": text += v
                    if time.time() - t > 0.06: flush(); t = time.time()
            except urllib.error.HTTPError as e: self.live.add(kernel, "bad", "the conversation grew too long: " + e.read().decode(errors="replace")[:200]); break
            finally: self.live.writing(-1)
            if dropped:                                      # paused half way: this turn is done again
                self.live.cut(kernel, shown)
                turn -= 1; text = talk["text"]; continue
            flush()
            if not calls or turn >= READS:
                if free or "<<<<<<< SEARCH" in text or turn > READS: break
                with self.mx: msgs += [{"role": "assistant", "content": text or "I have read enough."}, {"role": "user", "content": ANSWER}]
                continue
            more = [{"role": "assistant", "content": text, "tool_calls": [{"id": x["id"], "type": "function", "function": x["function"]} for x in calls]}]; left = READS - 1 - turn
            for x in calls:
                f = x["function"]; out = self.tool(f["name"], f["arguments"]); more.append({"role": "tool", "tool_call_id": x["id"], "content": out})
                self.live.add(kernel, "read", f["name"] + " " + f["arguments"] + "\n" + out)
            more[-1]["content"] += f"\n\n[{left} more turns of reading]" if left else "\n\n[No more reading. " + ANSWER + "]"
            with self.mx: msgs += more; reads += [x["function"]["name"] + " " + x["function"]["arguments"] for x in calls]
        with self.mx: c.pop("talk")
        return text, used, reads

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

    def propose(self, n, src, c, attempt):
        """one kernel's change: asked for, checked by the rules, and noted"""
        k = c["kernel"]; a, _, e = self.kernel(src, k); old = [f"- {x['idea']}: {x['verdict']}" for x in self.past(k)][-6:]
        q = f"The kernel (stage '{c['stage']}' of the step):\n\n{src[a:e]}\n"
        logs = [x["log"] for x in self.sessions()][-3:]
        if logs: q += "\nThe logs of the last sessions:\n" + "\n\n".join(logs)[-5000:] + "\n"
        if old: q += "\nAlready tried on this kernel, do not repeat:\n" + "\n".join(old) + "\n"
        if c["errors"]: q += f"\nYour last answer was:\n{c['reply'][-3000:]}\n\nIt was refused: {c['errors'][-1]}\nCorrect it.\n"
        r, u, reads = self.ask(k, c, q); m = re.search(r"IDEA:\s*(.+)", r); new, why = self.edit(src, k, r)
        with self.mx:
            c.update(reads=reads, reply=r, prompt=q, tries=attempt + 1, idea=(m.group(1) if m else "no idea given").strip()[:300])
            if why: c["errors"].append(why)
            else: c["src"] = new
        log(f"  {k} try {attempt + 1}: {u['completion_tokens']} tokens - {c['idea'][:110]}" + (f" [refused: {why[:90]}]" if why else ""))
        self.live.mark(k, idea=c["idea"], status="refused" if why else "waiting for the build")
        if why: self.live.add(k, "bad", "refused: " + why)
        self.save()

    def round(self, n, count):
        """one round, or the rest of it: every step looks at what the checkpoint has already"""
        src = open(self.src, encoding="utf-8", newline="").read().replace("\r\n", "\n"); ck = None
        if os.path.exists(self.ckpt):
            ck = json.load(open(self.ckpt, encoding="utf-8"))
            if ck["src"] != src or ck["n"] != n or ck.get("session") != self.ses["id"]: ck = None    # the engine has changed under it: the round starts over
        if not ck:
            seen = {k: len(self.past(k)) for k, _ in KERNELS}; picks = sorted(KERNELS, key=lambda k: seen[k[0]])[:count]
            ck = {"n": n, "session": self.ses["id"], "src": src, "state": {k: {"kernel": k, "stage": s, "errors": [], "tries": 0} for k, s in picks}, "want": None, "t": None, "pairs": {}, "cards": [], "tokens": 0, "secs": 0, "peak": 0}
        self.ck = ck; state = ck["state"]; file = lambda tag: os.path.join(self.tree, "engine", f"self_{tag}.exe")
        self.live.set(round=n, cards=ck["cards"], tokens=ck["tokens"], secs=ck["secs"], peak=ck["peak"], active=None, stage="read", phase=f"round {n}: starting the engine")
        ready = lambda c: c.get("built") and os.path.exists(file(c["kernel"]))
        with cf.ThreadPoolExecutor(9) as pool:
            base = None if os.path.exists(file("base")) and ck.get("base") else pool.submit(self.build, src, "base")
            for attempt in range(3):
                turn = [k for k, c in state.items() if not c.get("src") and c["tries"] <= attempt]
                if turn:
                    if self.server is None: self.serve()
                    self.live.set(phase=f"round {n}: the model works on {len(turn)} kernels at once" + (f", try {attempt + 1}" if attempt else ""), stage="think")
                    for k in turn:
                        if not attempt and "talk" not in state[k]: self.live.card(k, state[k]["stage"])
                    for again in range(3):
                        with cf.ThreadPoolExecutor(self.width) as talks:
                            fs = [talks.submit(self.propose, n, src, state[k], attempt) for k in turn if state[k]["tries"] <= attempt]
                            try: self.wait(fs); break
                            except (OSError, http.client.HTTPException) as e: log(f"  the engine stopped answering: {e!r}")
                        if again == 2: sys.exit("the engine keeps failing: see server.log")
                        self.stop(); self.serve()             # each talk goes on at the turn it had reached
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
        b = st.median(t["base"]); self.live.set(base_us=b)
        for k in live:
            gain = 100 * (b - st.median(t[k])) / b; state[k].update(us=t[k], base_us=t["base"], gain=gain, verdict=f"same tokens, {gain:+.2f} % speed")
        for k in sorted((k for k in live if state[k]["gain"] > 0.4), key=lambda k: -state[k]["gain"]):
            self.live.set(phase=f"round {n}: {k} looks faster, six more pairs to be sure", active=k); c = state[k]
            g, wins, c["confirm"] = self.pairs(bexe, file(k), ck["pairs"].setdefault(k, [[], []]), k); c["gain"] = g; c["held"] = g > 0.3 and wins >= 5
            c["verdict"] = f"same tokens, {g:+.2f} % speed over six more pairs ({wins} won), " + ("held" if c["held"] else "did not hold")
        now = src
        for k, c in state.items():
            if not c.get("held"): continue
            a, _, e = self.kernel(c["src"], k); text = c["src"][a:e]; a, _, e = self.kernel(now, k); now = now[:a] + text + now[e:]
            self.ses["held"].append({"kernel": k, "round": n, "idea": c["idea"], "gain": c["gain"], "text": text}); self.write(now)
            self.commit(f"{k}: {c['idea']}\n\nProposed by the served Qwen4 35B-A3B: same tokens, {c['gain']:+.2f} % over six pairs.", "engine/q4.cu")
        with open(self.journal, "a", encoding="utf-8") as f:
            for k, c in state.items():
                x = {q: v for q, v in c.items() if q not in ("src", "built", "same", "tries", "talk")}; x.update(round=n, session=self.ses["id"], time=time.strftime("%Y-%m-%d %H:%M"))
                f.write(json.dumps(x, ensure_ascii=False) + "\n"); log(f"  {k}: {c['verdict']}")
        for k, c in state.items():
            self.live.add(k, "kept" if c.get("held") else "verdict", c["verdict"]); self.live.mark(k, status="held" if c.get("held") else "did not go on", gain=c.get("gain"), verdict=c["verdict"])
            if os.path.exists(file(k)): os.remove(file(k))
        self.ses["done"] += 1; self.keep_ses(); os.remove(self.ckpt); os.remove(bexe); log(f"round {n}: baseline {b:.1f} us a step")


    # ---- the session
    def git(self, *a): return subprocess.run(["git", *a], cwd=self.tree, capture_output=True, text=True, check=True).stdout.strip()

    def commit(self, text, *files):
        self.git("add", "--", *files)
        if self.git("diff", "--cached", "--name-only"): self.git("-c", "user.email=" + self.git("log", "-1", "--format=%ae"), "commit", "-q", "-m", text)

    def write(self, src):
        nl = "\r\n" if "\r\n" in open(self.src, encoding="utf-8", newline="").read() else "\n"
        open(self.src, "w", encoding="utf-8", newline="").write(src.replace("\n", nl))

    def sessions(self):
        p = os.path.join(self.state, "sessions.jsonl"); return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []

    def keep_ses(self):
        p = os.path.join(self.state, "session.json"); json.dump(self.ses, open(p + ".new", "w", encoding="utf-8"), ensure_ascii=False); os.replace(p + ".new", p)

    def pairs(self, base, exe, xy, card):
        """six runs each, interleaved, going on from the ones there are: the gain in per cent, the pairs won, the times"""
        x, y = xy
        while len(y) < 6:
            if len(x) == len(y): x.append(self.run(base, PROMPTS[0], 400)[1])
            y.append(self.run(exe, PROMPTS[0], 400)[1]); self.save(); self.keep_ses(); self.live.mark(card, laps=y, base=x, status="being confirmed")
        return 100 * (st.mean(x) - st.mean(y)) / st.mean(x), sum(q < p for p, q in zip(x, y)), xy

    def session(self, rounds, count):
        """one session, or the rest of it"""
        p = os.path.join(self.state, "session.json")
        if os.path.exists(p): self.ses = json.load(open(p, encoding="utf-8"))
        else:
            i = max([x["id"] for x in self.sessions()] + [x.get("session") or 1 for x in self.live.past()], default=0) + 1; b = f"{LINE}-s{i:02d}"
            self.git("switch", "-q", LINE); self.git("switch", "-q", "-C", b)
            src = open(self.src, encoding="utf-8", newline="").read().replace("\r\n", "\n")
            self.ses = {"id": i, "branch": b, "rounds": rounds, "done": 0, "src": src, "held": [], "answer": None, "pairs": [[], []], "began": time.strftime("%Y-%m-%d %H:%M")}; self.keep_ses()
            log(f"session {i} on {b}")
        s = self.ses; self.live.set(session=s["id"], rounds=s["rounds"], first=max([x["round"] for x in self.live.past()], default=0) - s["done"] + 1)
        while s["done"] < s["rounds"]: self.round(max([x["round"] for x in self.live.past()], default=0) + 1, count)
        self.close()

    def close(self):
        s = self.ses; tried = [x for x in self.live.past() if x.get("session") == s["id"]]; held = {}
        for h in s["held"]: held.setdefault(h["kernel"], []).append(h)
        self.ck = {"closing": True}; card = "the decision"; self.live.set(cards=[], phase=f"session {s['id']}: the model reads the results and decides", stage="adopt", active=None); self.live.card(card, f"the end of session {s['id']}")
        if not s["answer"]:
            q = f"Session {s['id']}, {s['rounds']} rounds. Every attempt:\n" + "\n".join(f"- {x['kernel']}: {x['idea']} RESULT: {x['verdict']}" for x in tried)
            q += "\n\nThe changes that held, and can be kept:\n" + ("\n".join(f"- {h['kernel']} (round {h['round']}, {h['gain']:+.2f} %): {h['idea']}" for h in s["held"]) or "none")
            if self.sessions(): q += "\n\nThe last session's log:\n" + self.sessions()[-1]["log"]
            if self.server is None: self.serve()
            with cf.ThreadPoolExecutor(1) as one: s["answer"] = self.wait([one.submit(self.ask, card, {}, q, DECIDE, True)])[0][0]
            self.keep_ses()
        m = re.search(r"KEEP:([^\n]*)", s["answer"]); keep = [k for k in held if m and re.search(r"\b" + k + r"\b", m.group(1))]
        text = s["answer"].split("LOG:", 1)[-1].strip()[:4000]; src = s["src"]; gain = None; why = "nothing held" if not held else "the model kept none of what held" if not keep else None
        for k in keep: a, _, e = self.kernel(src, k); src = src[:a] + held[k][-1]["text"] + src[e:]
        self.live.mark(card, idea="Keeps " + ", ".join(keep) if keep else "Keeps nothing from this session")
        if keep:
            self.live.set(phase=f"session {s['id']}: what it chose is built as one engine"); f = {}
            with cf.ThreadPoolExecutor(2) as pool: f = {t: pool.submit(self.build, x, t) for t, x in (("line", s["src"]), ("chosen", src))}
            (old, e1), (new, e2) = f["line"].result(), f["chosen"].result()
            if not (old and new): why = "it does not build: " + (e1 or e2)
            else:
                self.breath(); self.stop(); self.live.set(phase=f"session {s['id']}: the chosen engine against the one in use")
                if self.tokens(old) != self.tokens(new): why = "together they change the tokens"
                else:
                    gain, wins, _ = self.pairs(old, new, s["pairs"], card)
                    if gain <= 0.3 or wins < 5: why = f"together they are not faster: {gain:+.2f} %, {wins} of 6 pairs"
                    else: self.live.set(phase=f"session {s['id']}: the server is built with it"); why = self.adopt(src)
            for x in (old, new):
                if x and os.path.exists(x): os.remove(x)
        taken = bool(keep) and why is None; self.write(src if taken else s["src"])
        end = f"Taken in: {', '.join(keep)}, {gain:+.2f} % speed, the same tokens." if taken else f"Nothing taken in: {why}."
        name = f"selfwork/session-{s['id']:02d}.md"; os.makedirs(os.path.join(self.tree, "selfwork"), exist_ok=True)
        body = f"# Session {s['id']}\n\n{s['began']} to {time.strftime('%Y-%m-%d %H:%M')}, {s['rounds']} rounds, {len(tried)} attempts, {len(s['held'])} held.\n{end}\n\n## The model's log\n\n{text}\n\n## Every attempt\n\n" + "\n".join(f"- {x['kernel']}: {x['idea']} **{x['verdict']}**" for x in tried) + "\n"
        open(os.path.join(self.tree, name), "w", encoding="utf-8", newline="\n").write(body); self.commit(f"Session {s['id']} closed. {end}", "engine/q4.cu", name)
        self.git("switch", "-q", LINE); self.git("-c", "user.email=" + self.git("log", "-1", "--format=%ae"), "merge", "-q", "--no-ff", "-m", f"Session {s['id']}: {end}", s["branch"])
        x, y = s["pairs"]; r = {"id": s["id"], "branch": s["branch"], "began": s["began"], "ended": time.strftime("%Y-%m-%d %H:%M"), "attempts": len(tried), "held": len(s["held"]), "kept": keep if taken else [], "gain": gain if taken else None,
                              "us": st.mean(y) if taken else None, "end": end, "log": text, "commit": self.git("rev-parse", "--short", "HEAD")}
        with open(os.path.join(self.state, "sessions.jsonl"), "a", encoding="utf-8") as f: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        self.live.add(card, "kept" if taken else "verdict", end); self.live.mark(card, status="closed", verdict=end); self.ses = None; os.remove(os.path.join(self.state, "session.json")); log(f"session {r['id']} closed: {end}")


def leave_nothing_running():
    """this process and all it starts in one Windows job: when it ends, however it ends, they end"""
    k = ctypes.windll.kernel32; k.CreateJobObjectW.restype = k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint]; k.AssignProcessToJobObject.argtypes = [ctypes.c_void_p] * 2
    info = (ctypes.c_uint32 * 36)(); info[4] = 0x2000; j = k.CreateJobObjectW(None, None)       # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not (k.SetInformationJobObject(j, 9, info, 144) and k.AssignProcessToJobObject(j, k.GetCurrentProcess())): log("no job object: stop the engine by hand if this program is killed")


if __name__ == "__main__":
    leave_nothing_running(); w = Work(*sys.argv[1:5]); rounds, count = (int(sys.argv[5]) if len(sys.argv) > 5 else 3), (int(sys.argv[6]) if len(sys.argv) > 6 else 8)
    try:
        while True:
            w.breath(True); w.session(rounds, count); w.pause(True)
    finally: w.stop()
