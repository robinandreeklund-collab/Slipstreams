"""The model works on its own engine, a session at a time: it proposes changes to the kernels, they are built, run and
measured, and what keeps every token and is better is taken in. Everything runs on this machine, and only when asked to.

  python -I tools/selfwork.py <work tree> <packed dir> <drafter dir> <state dir> [rounds a session] [candidates a round]

NOTHING STARTS BY ITSELF. The program starts with nothing on the card and waits. A session begins when somebody presses
one of its goals on the page, http://127.0.0.1:8260/self, and when it is over the card is empty again until the next press:
  decode   the launches a chat writes with, with drafts and without
  prefill  a long prompt, read in launches of 4,096 columns
  cache    the next message of a kept conversation, read in launches of 256
  size     the memory the engine keeps and works in beside the weights
Whatever the goal, all of them are measured: a change must not slow any other by more than 0.3 % nor take more memory.
Quality is the barrier. What changes a token is never taken in by such a session. If it is faster all the same, and its text
does not fall apart, it goes into a group. A fifth goal, review, is a session without the model that measures the group: each
change by itself, then those that passed as one engine. It must say the same whichever way it is run, foretell a text and follow
the model in floating point no worse than the engine the group began from, be faster in one use and slower in none. Then it
waits: a person approves what has been measured, or throws it away.

The work tree's branch is the model's line: the engine it is served by. A session
  1. checks out a branch of its own from the line, with the logs the sessions before it left (selfwork/session-NN.md);
  2. measures where the goal's time or memory goes and runs a fixed number of rounds. In a round the model works on
     several parts of the engine at once, an answer each. A part is the kernels that follow one another in a stage, how
     they are launched, and the stage's tuning constants. The model has the source, the measured map, what came of earlier
     attempts, the last logs, and two tools to search and read the engine's source and notes. First it orders experiments:
     changes that are only timed. With their results it proposes one change.
     A change is search / replace blocks inside the part's kernels, other numbers of blocks and threads, or another
     value of a constant: device code and sums of known names only, no preprocessor line, no assembly, no call from
     the host's side, so it can reach no file and no network. The same change is not tried twice.
     Every candidate is a copy of the source with its own program; a refused form or a build error goes back to
     the model, with six answers in all. Then the server is stopped (the card does not hold two) and they run against
     the unchanged one: the same tokens in nine ways of using the engine, and then the proof of tools/proof.py, pair by
     pair until a gain is proven or not worth going on for. What holds is committed to the session's branch with its pairs.
     Small gains that could not be proven one by one are built as one engine and proven together;
  3. ends: the model is shown every result, decides which of the changes that held go in, and writes the log. What it
     chose is built as one engine and a server, which must give the line's tokens and replies and be better;
  4. is merged into the line, with the changes or with the log alone.
The engine that runs is never edited. The line is never merged into main or pushed from here. Every attempt goes to
<state dir>/journal.jsonl, which could be trained on. <state dir>/long-ids.txt is the long text: some 32,000 ids, commas between.

Pause on the page empties the card within seconds: the answer or the run under way is dropped and done again later. Every
step is written to <state dir>, so a session goes on at the step it had reached. While nothing is at work the page can also
start the engine for the chat alone. SELF_LOCK=<script> is a lock shared with other work on the card, taken before
anything is started on it and given back when it is empty: <script> take <who> <what>, <script> free <who>.
SELF_BUILDS=<n> builds at most n engines at once, on 2n cores and behind everything else: 1 keeps the machine quiet.
"""
import concurrent.futures as cf, ctypes, glob, hashlib, http.client, json, os, queue, re, shutil, statistics as st, struct, subprocess, sys, threading, time, urllib.parse, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import proof

BUILDS = int(os.environ.get("SELF_BUILDS") or 0); ROOM_TO_BUILD, BUILDING = threading.Semaphore(BUILDS or 9), []


def still():
    """nothing is measured while an engine is being built"""
    while BUILDING: time.sleep(0.1)


LINE, PORT, LIVE, READS, ROOM = "self/35b", 8212, 8260, 5, 22000              # READS, ROOM: turns of reading, and characters read, before the model has to answer
FORM = ("One or more changes, each in one of these forms.\n"
        "Code inside a kernel you were given, the SEARCH text copied character for character and occurring once in those kernels:\n"
        "<<<<<<< SEARCH\nold lines\n=======\nnew lines\n>>>>>>> REPLACE\n"
        "Another number of blocks or threads, by the number the launch has in the list (the stream s stays last; only numbers and the names the launches already use):\n"
        "LAUNCH 1: k4_name<2>(B * 8, 128, 0, s)\n"
        "Another value of a constant in the list:\nSET NAME 8\n"
        "Signatures stay as they are and no argument can be added; a kernel can read gridDim and blockDim. No code fences.")
RULES = ("You are an expert CUDA engineer optimizing the inference engine that is running you, on an RTX 5090 (Blackwell, 170 SMs, 32 lanes a warp). "
         "You are given one part of the engine: kernels that follow one another, their launches and their constants, and a measured map. "
         "Reordering loads and dropping single barriers inside one kernel has been tried many times and gave nothing measurable. What can matter: how the work is split "
         "over blocks and warps, work moved from one kernel to the one before or after it, bytes not read, and waiting on the one before. "
         "A change is judged by a proof: gains from about 0.1 % can be shown, and small ones are tried together. It must not slow anything else the engine does by more than 0.3 %. "
         "You can read the whole engine with search_source and read_source: the helpers, the launches, and the notes on what was already measured. A few reads are enough.\n")
SYSTEM = RULES + ("Propose exactly ONE change that reaches the goal of this session while every output bit stays identical: floating point additions keep their order and the same values are written. "
                  "It may touch several kernels of the part. If your experiments showed something that helps, build on that.\nAnswer with one line 'IDEA: ...' and then the change.\n") + FORM
EXPLORE = RULES + ("Before you propose anything you can order up to TWO experiments. Each is a change that is built and timed against the engine as it is: you get what the goal is measured by, the time of "
                   "each stage of this part, and whether the tokens stayed the same. An experiment may break the output: it is for finding out what limits this part, for example twice and half "
                   "the blocks, or a piece of work left out to see what it costs. Nothing from it is kept.\n"
                   "Answer with, for each experiment, one line 'EXPERIMENT: what it answers' and then its change.\n") + FORM
CHANGE = re.compile(r"^(?:<<<<<<< SEARCH|LAUNCH \d|SET \w)", re.M)
BARE = lambda c: re.sub(r"//[^\n]*|/\*.*?\*/", "", c, flags=re.S)
TIGHT = lambda c: re.sub(r"\s", "", BARE(c))
# The engine as one text: its files one after the other, a mark before each. In it a kernel is named by its name, its n-th launch name@n
# (in q4.cu) and a constant =NAME; a change is {name: new text}.
MARK = re.compile(r"^//@@ (\S+)\n", re.M)
V = lambda n: r'getenv\("' + n + r'"\)\) : (\d+)'
CONST = {"Q4_SLMAX": r"^#define Q4_SLMAX (\d+)", "Q4MX_EARLY": r"^#define Q4MX_EARLY (\d+)", "Q4_RCH": r"^#define Q4_RCH (\d+)",
         "aSLICE": r"constexpr int aSLICE = (\d+)", "aSEL": r"\baSEL = (\d+)", "ISG": r"^constexpr int ISG = (\d+)", "CVW": r"^constexpr int CVW = (\d+)", "MCW": r"^constexpr int MCW = (\d+)",
         **{n: V(n) for n in ("Q4_MMW", "Q4_MXW", "Q4_SLICE", "Q4_PIPE", "Q4_NWW", "Q4_MMP", "Q4_WCT", "Q4_WIDEX", "Q4_G16CL", "Q4_WARMC", "Q4_SHARE", "Q4_MMWIDE")}}
# The parts of the engine a goal is worked on: the kernels with the launches of theirs that can be changed, the stages they are in, the constants
PARTS = {
    # one token a step, and the launches with drafts
    "gate": ({"k4_mix_dn": (0, 1, 2), "mixv": (), "k4_mix_un": (0,)}, ("gate: norm and down product", "gate: up and mix"), ()),
    "products": ({"k_mmq": ()}, ("deltanet: in product", "out product", "shared: gate+up product", "shared: down product", "head product"), ("Q4_MMW", "Q4_SLMAX")),
    "experts": ({"k_mmx": ()}, ("experts: gate+up product", "experts: down product"), ("Q4_MXW", "Q4MX_EARLY")),
    "deltanet": ({"k4_g16_step": (0,)}, ("deltanet: one kernel",), ()),
    "router": ({"k4_rlogn": (0,), "k4_router": (0,)}, ("router: logits", "router: choice"), ()),
    "attention": ({"k4_attn_prep": (0,), "k4_attn_comb": (0,)}, ("attention: prepare", "attention: combine"), ()),
    "rounding": ({"k4_emit_w": (0, 1, 2), "k4_act": (0, 1)}, ("gate: round", "out: round", "shared: activation", "experts: activation"), ()),
    "residual": ({"k4_write": (0,), "k4_moe_fin": (0,)}, ("write back", "experts: sum and write back"), ()),
    "chatgate": ({"k4_mix_in_w": (0,), "k4_mix_un": (1, 2, 3)}, ("gate: norm", "gate: down product"), ()),
    "chatdelta": ({"k4_g16_cl4": ()}, ("deltanet: one kernel",), ("Q4_G16CL", "Q4_WARMC")),
    # a long prompt: 4,096 columns
    "wide experts": ({"k_mmj": (), "k4_acted": (0,)}, ("experts: gate+up product", "experts: activation", "experts: down product"), ("Q4_WCT", "Q4_WIDEX")),
    "wide softmax": ({"k4_attn_mm": ()}, ("attention: softmax",), ("aSLICE",)),
    "wide attention": ({"k4_attn_prepw": (0,), "k4_attn_comb": (0,), "k4_iscore": (0, 1), "k4_ichoose": (0,)}, ("attention: prepare", "attention: combine", "attention: select"), ("aSLICE", "aSEL", "ISG")),
    "wide products": ({"k_mmp": ()}, ("deltanet: in product", "out product", "gate: down product", "attention: in product", "shared: gate+up product", "shared: down product"), ("Q4_MMP",)),
    "wide gate": ({"k4_mix_in_wf": (0, 1, 2), "k4_mix_ux": ()}, ("gate: norm", "gate: up and mix"), ()),
    "wide rounding": ({"k4_emit_ww": (0, 1, 2), "k4_gdn_round": (0,)}, ("gate: round", "out: round"), ()),
    "wide deltanet": ({"k4_g16_prepc": (), "k4_g16_convv": (0,), "k4_g16_state": (0,)}, ("deltanet: conv and packets", "deltanet: conv v", "deltanet: walk"), ("CVW",)),
    "wide router": ({"k4_rlogw": (0, 1), "k4_routerw": (0,), "k4_grpa": (), "k4_grpb": (), "k4_grpc": ()}, ("router: logits", "router: choice", "router: group"), ("Q4_RCH",)),
    # the next message of a conversation: 256 columns
    "turn experts": ({"k_mmw": (), "k4_groupw": (0,)}, ("experts: gate+up product", "experts: down product", "router: group"), ("Q4_WIDEX", "Q4_WCT", "Q4_MMWIDE")),
    "turn gate": ({"k4_mix_in_ww": (0,), "k4_mix_uw": (0, 1)}, ("gate: norm", "gate: up and mix"), ("Q4_NWW", "MCW")),
    "turn products": ({"k_mmp": ()}, ("deltanet: in product", "out product", "gate: down product", "attention: in product", "shared: gate+up product", "shared: down product"), ("Q4_MMP", "Q4_SHARE")),
    "turn attention": ({"k4_attn_prepw": (0,), "k4_iscore": (0, 1), "k4_ichoose": (0,)}, ("attention: prepare", "attention: select"), ("ISG",)),
    "turn rounding": ({"k4_emit_w": (0, 1, 2), "k4_act": (0, 1), "k4_write4": (0,)}, ("gate: round", "out: round", "shared: activation", "experts: activation", "write back"), ()),
    "turn deltanet": ({"k4_g16_prepc": (), "k4_g16_convv": (0,), "k4_g16_state": (0,)}, ("deltanet: conv and packets", "deltanet: conv v", "deltanet: walk"), ("CVW",)),
    # what the engine works in
    "room of a launch": ({}, (), ("Q4_SLICE", "Q4_PIPE", "aSLICE", "aSEL")),
    "room of the experts": ({}, (), ("Q4_WIDEX", "Q4_WCT", "Q4_NWW"))}
# a goal: its parts, what it is measured by (the first is the one shown), and the words for it
GOALS = {
    "decode": (tuple(PARTS)[:10], ("chat", "plain"), "make the step faster: the launches with drafts that a chat runs on, and the plain step of one token"),
    "prefill": (tuple(PARTS)[10:18], ("prefill",), "make reading a long prompt faster: launches of 4,096 columns, each a position of one text, at a context of 32K. The card reads at its power limit, so work left out counts and waiting does not"),
    "cache": (tuple(PARTS)[18:24], ("turn",), "make the next message of a conversation faster to read. All before it is kept on the card, so what is read is short: launches of 256 columns behind a long context"),
    "size": (tuple(PARTS)[24:], (), "make the engine need less memory beside its weights, so that longer contexts and more conversations fit. Only the constants can be changed, and no speed may be lost")}
REVIEW = ((), ("plain", "chat", "prefill", "turn"), "review the group")
UNIT = {"chat": "a launch with drafts", "plain": "a step", "prefill": "a launch of 4,096 columns", "turn": "a launch of 256 columns"}
SLACK, WORTH = 16.0, 8.0                                      # megabytes: what a faster engine may take more, and the least that counts as a saving
CHAT = ("\nThis part's kernels run only in launches of two columns and more, which is what a chat with drafts runs on: every launch reads the last token and one to seven drafted ones as columns "
        "of one batch (B, or cc, is their number). The plain step of one column does not use them, so the map below does not show them. One reply of 778 tokens took 290 launches, by their width: "
        "2 columns 31 launches of 2.89 ms, 3: 81 of 3.31, 4: 72 of 3.44, 5: 41 of 3.82, 6: 29 of 4.11, 7: 16 of 4.39, 8: 18 of 4.58. The plain step is 2.38 ms.\n")
PROMPTS = ["248045,846,198,7734,1206,4838,264,2716,6160,13,248046,198,248045,74455,198", "785,6722,315,9625,374"]


TRIES = 6                                                                    # answers a part has for a change that is in the right form and builds
ANSWER = "Answer now, in the form you were given: the line 'IDEA: ...' (or 'EXPERIMENT: ...' for each experiment, if those were asked for), then the change."
DECIDE = ("You are the engineer of the inference engine that is running you, at the end of a work session on it. You see what was tried and measured. "
          "Decide which of the changes that held go into the engine: leave out one whose gain could be noise or that makes the code fragile. "
          "Then write the log that the next session starts from: what was tried and why it did or did not help, what that says about where the time is, "
          "and two or three concrete things to try next. Plain and short, at most 15 lines. Only state what the results show, and use the counts you are given.\n"
          "Answer in exactly this form:\nKEEP: the names of the parts as the list of what held gives them, with commas between, or none\nLOG:\nthe log")
TOOLS = [{"type": "function", "function": {"name": "search_source", "description": "Lines of the engine's source and notes that match a regular expression, as file:line: text",
          "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]}}},
         {"type": "function", "function": {"name": "read_source", "description": "Lines of one file of the engine, at most 150 at a time",
          "parameters": {"type": "object", "properties": {"file": {"type": "string"}, "start": {"type": "integer"}, "count": {"type": "integer"}}, "required": ["file", "start"]}}}]


def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)


class Live:
    """What the page shows: a state a new reader gets whole, and every change to it after that."""
    def __init__(self, page, journal, work):
        self.work, self.lock, self.readers, self.page, self.journal = work, threading.Lock(), [], page, journal
        self.s = {"phase": "nothing is running: choose a goal to start a session", "since": time.time(), "jobs": [], "chat": False, "paused": True, "goal": None, "session": 0, "rounds": 0, "round": 0, "stage": "rest", "active": None, "base_us": None, "tokens": 0, "secs": 0, "peak": 0, "writing": 0, "gpu": None, "map": None, "own": {}, "pool": [], "result": None, "cards": []}
        me = self
        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_GET(self):
                path, _, ask = self.path.partition("?"); path = path.rstrip("/"); ask = dict(urllib.parse.parse_qsl(ask))
                if path == "/self": return self.send(open(me.page, "rb").read(), "text/html; charset=utf-8")
                if path == "/self/status": return self.send(json.dumps({k: me.s[k] for k in ("phase", "chat", "paused", "goal")}).encode(), "application/json")
                if path == "/self/journal": return self.send(json.dumps([{k: x.get(k) for k in ("time", "round", "kernel", "stage", "idea", "verdict", "kept", "gain", "us", "base_us", "confirm", "errors", "reads", "reply", "session", "held", "goal")} for x in me.past()]).encode(), "application/json")
                if path == "/self/sessions": return self.send(json.dumps(me.work.sessions()).encode(), "application/json")
                if path == "/self/source":               # a file the model may read, as it stands in the work tree
                    p = me.work.files().get(ask.get("f")); return self.send(open(p, "rb").read().replace(b"\r\n", b"\n"), "text/plain; charset=utf-8") if p else self.send_error(404)
                if path == "/self/commits": return self.send(json.dumps(me.work.commits()).encode(), "application/json")
                if path == "/self/commit": x = me.work.one_commit(ask.get("h", "")); return self.send(json.dumps(x).encode(), "application/json") if x else self.send_error(404)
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
                if self.headers.get("Content-Type") != "application/json" or self.path not in ("/self/pause", "/self/continue", "/self/chat", "/self/decide"): return self.send_error(404)
                try: b = json.loads(self.rfile.read(min(4096, int(self.headers.get("Content-Length") or 0))) or b"{}")
                except ValueError: return self.send_error(400)
                if not isinstance(b, dict): return self.send_error(400)
                if self.path == "/self/chat": me.work.talk = bool(b.get("on"))
                elif self.path == "/self/pause": me.work.pause(True)
                elif self.path == "/self/decide":
                    if not me.work.decide(b.get("approve")): return self.send_error(409)
                elif not me.work.pause(False, b.get("goal")): return self.send_error(409)
                self.send(b"{}", "application/json")
            def send(self, b, t):
                self.send_response(200); self.send_header("Content-Type", t); self.send_header("Content-Length", str(len(b))); self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(b)
        self.jobs, self.ratio, self.win, self.said = 0, 3.4, [], 0.0           # characters a token, measured at every turn's end; the last second's text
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
    def job(self, kind, who, what, **kw):
        """something that takes a while has begun: a build, or a run on the card. done() says how it ended"""
        with self.lock:
            self.jobs += 1; j = {"id": self.jobs, "kind": kind, "who": who, "what": what, "t0": time.time(), **kw}; self.s["jobs"] = self.s["jobs"][-79:] + [j]; self.tell({"job": j})
        return j
    def done(self, j, ok, **kw):
        with self.lock: j.update({"t1": time.time(), "ok": ok, **kw}); self.tell({"job": dict(j)})
    def set(self, **kw):
        if "phase" in kw: kw["since"] = time.time()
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


def named(exe):
    """whose build it is, in words: self_gate_x0.exe is the first experiment on the gate"""
    n = os.path.basename(exe)[:-4].removeprefix("self_"); m = re.fullmatch(r"(.+)_x(\d)", n)
    return f"{m[1]}, experiment {int(m[2]) + 1}" if m else {"base": "the engine as it is", "line": "the engine as it is", "map": "the engine as it is", "chosen": "the chosen engine"}.get(n, n)


class Words:
    """token ids as text, by the table the server has (tools/make_tok.py)"""
    def __init__(self, pack):
        self.b = open(os.path.join(pack, "tok.bin"), "rb").read(); at = 12 if struct.unpack_from("<I", self.b, 4)[0] == 2 else 8
        self.n = struct.unpack_from("<I", self.b, at)[0]; self.at = at + 4; self.blob = self.at + 4 * (self.n + 1)
    def __call__(self, ids):
        r = []
        for x in ids:
            if x.isdigit() and int(x) < self.n: a, e = struct.unpack_from("<II", self.b, self.at + 4 * int(x)); r.append(self.b[self.blob + a:self.blob + e])
        return b"".join(r).decode("utf-8", "replace")


class Bench(proof.Runner):
    """the proof's runs, each told to the page: when it began and ended, and what its steps took"""
    live, what, way, want, words = None, None, None, None, None
    WAYS = ("a short text", "another text", "with drafts", "the other text with drafts", "a longer prompt, then drafts", "eight conversations at once", "a long prompt, 4,096 at a time", "the same, 256 at a time", "the same, 1,024 at a time")
    def out(self, exe, *a, **env):
        what = self.what or "one run"
        kw = {"quality": True} if any(x in what for x in ("foretold", "floating point", "same in every way")) else {}
        if self.way is not None and self.way < 9:
            i = self.way; self.way += 1; what = f"same tokens? {i + 1} of 9: {self.WAYS[i]}"; kw = {"check": i, "way": self.WAYS[i], "text": self.say(i, self.want[i].split()[:220]) if self.want else ""}
        still(); self.last = j = self.live.job("run", named(exe), what, **kw); o = super().out(exe, *a, **env); self.live.done(j, o is not None); return o
    def told(self, what, fn, *a):
        was, self.what = self.what, self.what or what
        try: return fn(*a)
        finally: self.what = was
    def steps(self, exe, metric, which=0, new=900):
        got, t = self.told(UNIT[metric], super().steps, exe, metric, which, new); n = max(1, len(t) // 160)
        if t: self.live.done(self.last, True, t1=self.last["t1"], metric=metric, us=st.median(t), steps=len(t), times=[round(st.median(t[i:i + n]), 1) for i in range(0, len(t), n)])
        return got, t
    def stages(self, exe, metric): return self.told("where the time goes", super().stages, exe, metric)
    def memory(self, exe): return self.told("the memory it needs", super().memory, exe)
    def checks(self, exe, want=None):
        self.way, self.want, self.told_of = 0, want, []
        try: return super().checks(exe, want)
        finally: self.way = None
    def say(self, i, ids): return "   ".join(ids) if i == 5 else self.words(ids)       # the eight conversations are told by their signatures
    def seen(self, i, got, want):
        """one of the nine is done: the text, and where another one begins"""
        g, w = (got or "").split(), (want or got or "").split(); same = got is not None and g == w
        at = None if same else next((k for k, (x, y) in enumerate(zip(g, w)) if x != y), min(len(g), len(w))); j = self.last
        kw = {"same": same, "n": len(w), "at": at, "text": self.say(i, w[:220] if same else w[max(0, at - 90):at])}
        if not same: kw.update(was=self.say(i, w[at:at + 16]), now=self.say(i, g[at:at + 16]) if got is not None else None)
        self.live.done(j, j["ok"], t1=j["t1"], **kw); self.told_of.append(same)
        if want is not None and any(c["kernel"] == j["who"] for c in self.live.s["cards"]): self.live.mark(j["who"], checks=list(self.told_of), **({} if same else {"differs": {"way": self.WAYS[i], "at": at, "n": len(w), **{q: kw[q] for q in ("text", "was", "now")}}}))


class Work:
    def __init__(self, tree, pack, drafter, state):
        self.tree, self.pack, self.drafter, self.state = tree, pack, drafter, state
        os.makedirs(state, exist_ok=True)
        self.of = (None, ""); self.journal = os.path.join(state, "journal.jsonl")
        dims = open(os.path.join(pack, "dims.txt")).read().strip()
        dd = " ".join(l.strip() for l in open(os.path.join(drafter, "dims.txt")) if not l.startswith("#"))
        self.flags = dims.split() + dd.split()
        self.ckpt = os.path.join(state, "round.json"); self.ck, self.mx, self.width = None, threading.RLock(), 8; self.long = os.path.join(state, "long-ids.txt")
        self.go, self.up = threading.Event(), threading.Event()      # go: somebody has started the work; up: the card is ours and the work may use it
        self.goal, self.talk, self.holds, self.ses = None, False, False, None; self.locker = os.environ.get("SELF_LOCK")
        if not os.path.exists(self.long): sys.exit("there is no long-ids.txt in the state folder: 32,768 ids of a text, with commas between")
        p = os.path.join(state, "session.json")
        if os.path.exists(p): self.ses = json.load(open(p, encoding="utf-8")); self.goal = self.ses.get("goal", "decode")
        self.env = dict(os.environ); self.env["PATH"] = os.path.join(os.environ["CUDA_PATH"], "bin", "x64") + ";" + self.env["PATH"]
        self.prover = Bench(pack, drafter, self.env, tree, self.breath, self.up.is_set, self.long)
        self.server = None; self.live = Live(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "ui", "self.html"), self.journal, self); self.prover.live, self.prover.words = self.live, Words(pack)
        self.prover.ref = os.path.join(state, "quality"); self.said = None; self.live.set(pool=self.shown())
        if self.ses: self.live.set(goal=self.goal, session=self.ses["id"], phase="paused: the session waits for Continue")

    def past(self, kernel=None):
        if not os.path.exists(self.journal): return []
        r = [json.loads(l) for l in open(self.journal, encoding="utf-8")]
        return [x for x in r if kernel is None or x["kernel"] == kernel or x["kernel"] in PARTS.get(kernel, [{}])[0]]

    # ---- start, pause and continue
    def pause(self, on, goal=None):
        """False if it cannot start: a new session needs a goal, and one that is open keeps its own"""
        if on: self.go.clear(); self.up.clear()
        else:
            if self.ses is None and self.goal is None:
                if goal not in GOALS and not (goal == "review" and any(x["state"] == "waiting" for x in self.pool())): return False
                self.goal = goal
            self.talk = False; self.go.set()
        self.live.set(paused=on, goal=self.goal); return True

    def lock(self, take, what=""):
        """the card, shared with other work: taken before anything is started on it"""
        if not self.locker or take == self.holds: self.holds = take; return True
        who = "slipstream self-work"; sh = os.path.join(os.environ.get("ProgramFiles", ""), "Git", "bin", "bash.exe"); sh = sh if os.path.exists(sh) else shutil.which("bash")
        ask = lambda *a: subprocess.run([sh, self.locker, *a], capture_output=True, text=True, errors="replace")
        if not take: self.holds = ask("free", who).returncode != 0; return not self.holds
        while self.go.is_set() or self.talk:
            now = ask("who").stdout.strip()
            if now.startswith(who): ask("free", who); continue     # left by a run of this program that was killed
            if now == "free" and ask("take", who, what).returncode == 0: self.holds = True; return True
            time.sleep(1)
        return False

    def breath(self):
        """between two steps: goes on at once while the work is on; else the card is emptied, and this waits until somebody starts it"""
        if self.up.is_set(): return
        was, served = {k: self.live.s[k] for k in ("phase", "stage", "active")}, self.server is not None
        rest = "paused: the session waits for Continue" if self.ses else "nothing is running: choose a goal to start a session"
        while True:
            if not self.go.is_set():
                if not self.talk:
                    self.stop(); self.lock(False)
                    if self.live.s["phase"] != rest: self.live.set(phase=rest, stage="rest", active=None)
                elif self.server is None:
                    self.live.set(phase="waiting for the card, for the chat", stage="rest", active=None)
                    if self.lock(True, "the chat alone, until it is closed"):
                        self.live.set(phase="starting the engine for the chat"); self.serve(); self.live.set(phase="the chat has the engine")
                time.sleep(0.2); continue
            if not self.holds: self.live.set(phase="waiting for the card: other work has it")
            if not self.lock(True, f"a session of {self.goal}, until it is paused or over"): continue
            if served and self.server is None: self.serve()
            elif not served: self.stop()
            self.up.set()
            if self.go.is_set(): break
            self.up.clear()                                       # paused in the same moment
        self.live.set(**(was if self.ses else {"phase": "a session begins"}))

    def wait(self, fs):
        while not all(f.done() for f in fs): self.breath(); time.sleep(0.1)
        return [f.result() for f in fs]

    def save(self):
        if self.ck is None: return                               # a review keeps what it measured with the session
        self.ck.update({k: self.live.s[k] for k in ("cards", "tokens", "secs", "peak")})
        with self.mx:
            with self.live.lock: t = json.dumps(self.ck, ensure_ascii=False)
            open(self.ckpt + ".new", "w", encoding="utf-8").write(t); os.replace(self.ckpt + ".new", self.ckpt)

    # ---- the model
    def serve(self):
        env = dict(self.env, ENGINE_CTX="20480", ENGINE_DRAFTER=self.drafter)
        self.server = subprocess.Popen([os.path.join(self.tree, "engine", "serve-self.exe"), self.pack, "s4", str(self.width), str(PORT)], env=env, cwd=self.tree,
                                       stdout=subprocess.DEVNULL, stderr=open(os.path.join(self.state, "server.log"), "w"), **proof.FAIR)
        for _ in range(120):
            if self.server.poll() is not None: sys.exit("the server did not start: see server.log")
            try: urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=1); self.live.set(chat=True); break
            except OSError: time.sleep(0.5)
        else: sys.exit("the server does not answer")
        kept = re.search(r"(\d+) slots keep", open(os.path.join(self.state, "server.log"), encoding="utf-8", errors="replace").read())
        if not kept or int(kept[1]) < self.width: log(f"  WARNING: only {kept[1] if kept else 0} of {self.width} slots keep their conversation: every turn is read from the start")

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
        while turn + 1 < READS + 3:
            with self.mx: talk.update(turn=turn + 1, used=used, text=text); self.save()
            self.up.wait(); turn += 1; shown = self.live.steps(kernel); now("reading")
            b = {"messages": msgs, "max_tokens": 7000, "reasoning_effort": "low", "stream": True, "stream_options": {"include_usage": True}}
            if not free and turn <= READS + 1: b["tools"] = TOOLS          # also when the reading is over: the engine goes on from what it has read
            q = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
            text, calls, buf, kind, t, chars, dropped = "", [], "", None, time.time(), 0, False
            def flush():
                nonlocal buf
                if buf: self.live.add(kernel, kind, buf); buf = ""
            self.live.writing(1)
            try:
                for l in urllib.request.urlopen(q, timeout=300):
                    if not self.up.is_set(): dropped = True; break
                    if not l.startswith(b"data: {"): continue
                    d = json.loads(l[6:]); u = d.get("usage")
                    if u: self.live.turn_done(chars, u); used = {"completion_tokens": used["completion_tokens"] + u["completion_tokens"], "tokens_per_second": u.get("tokens_per_second") or 0}
                    if not d.get("choices"): continue
                    x = d["choices"][0]["delta"]
                    if x.get("tool_calls") and kind != "call": flush(); kind = "call"; now("opening the source")
                    for y in x.get("tool_calls") or ():             # a call comes in pieces: its name first, then its arguments as they are written
                        at = y.get("index", len(calls)); calls += [{"id": "", "function": {"name": "", "arguments": ""}} for _ in range(at + 1 - len(calls))]; w, f = calls[at], y.get("function") or {}
                        w["id"] = y.get("id") or w["id"]; w["function"]["name"] += f.get("name") or ""; w["function"]["arguments"] += f.get("arguments") or ""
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
                if free or CHANGE.search(text) or turn > READS + 1: break
                with self.mx: msgs += [{"role": "assistant", "content": text or "I have read enough."}, {"role": "user", "content": "There is no more reading. " + ANSWER}]
                continue
            more = [{"role": "assistant", "content": text, "tool_calls": [{"id": x["id"], "type": "function", "function": x["function"]} for x in calls]}]
            for x in calls:
                f = x["function"]; out = self.tool(f["name"], f["arguments"]); more.append({"role": "tool", "tool_call_id": x["id"], "content": out})
                self.live.add(kernel, "read", f["name"] + " " + f["arguments"] + "\n" + out)
            if sum(len(m["content"]) for m in msgs[2:] + more) > ROOM: turn = max(turn, READS - 1)          # the answer needs its room in the context
            left = READS - 1 - turn
            more[-1]["content"] += f"\n\n[{left} more turns of reading]" if left else "\n\n[No more reading. " + ANSWER + "]"
            with self.mx: msgs += more; reads += [x["function"]["name"] + " " + x["function"]["arguments"] for x in calls]
        with self.mx: c.pop("talk")
        return text, used, reads

    # ---- the source
    @staticmethod
    def kernel(src, name):
        """start and end of the definition of a kernel, or of a helper: from its template line, if any, to the closing brace"""
        m = re.search(r"(?:^template [^\n]*\n)?^(?:__global__ void (?:__\w+__\([^)]*\) )*|__device__ __forceinline__ \w+ )" + name + r"\(", src, re.M)
        if not m: raise ValueError(name + " is not in the source")
        i = src.index("{", src.index(")", m.end())); d = 0
        for j in range(i, len(src)):
            d += {"{": 1, "}": -1}.get(src[j], 0)
            if d == 0: return m.start(), i, j + 1
        raise ValueError(name)

    def span(self, src, key):
        """where a name of a change stands in the source"""
        if key[0] == "=":
            m = list(re.finditer(CONST[key[1:]], src, re.M)); assert len(m) == 1, key
            return m[0].span(1)
        if "@" in key:
            name, i = key.split("@"); return list(re.finditer(name + r"(?:<[^<>;]*>)?<<<.*?>>>", src[:src.index("//@@ v2.cu\n")]))[int(i)].span()
        a, _, e = self.kernel(src, key); return a, e

    def get(self, src, key): return src[slice(*self.span(src, key))]

    def put(self, src, new):
        for k, text in new.items(): a, e = self.span(src, k); src = src[:a] + text + src[e:]
        return src

    def launches(self, part): return [f"{k}@{i}" for k, n in PARTS[part][0].items() for i in n]

    def code(self, src, name, old, new):
        """why a kernel's new text is refused, or None"""
        a, body, _ = self.kernel(src, name); pre = lambda c: re.findall(r"^\s*#(?!pragma unroll).*", c, re.M); was, code = BARE(old), BARE(new)
        if not new.startswith(old[:body - a]): return f"the signature of {name} must stay as it is"
        if any(new.count(x) > old.count(x) for x in ('"', "\\", "%:", "??")): return "no strings, line joins or other spellings of # in a kernel"
        if pre(was) != pre(code) or re.search(r"\basm\b|__asm|__host__|_Pragma|\bimport\b", code): return "only device code without assembly or new preprocessor lines"
        d, b = 0, code[code.index("{", code.index(")", code.index(name))):]
        for k, c in enumerate(b):
            d += {"{": 1, "}": -1}.get(c, 0)
            if d == 0 and b[k + 1:].strip(): return f"the edit closes {name} early"
        return "the braces do not match" if d else None

    def edit(self, src, part, reply):
        """the reply's change as {name: new text}, or the reason it is refused"""
        kernels, _, consts = PARTS[part]; places = self.launches(part); new = {k: self.get(src, k) for k in kernels}
        blocks = re.findall(r"<<<<<<< SEARCH\r?\n(.*?)\r?\n=======\r?\n(.*?)\r?\n?>>>>>>> REPLACE", reply, re.S)
        rest = re.sub(r"<<<<<<< SEARCH.*?>>>>>>> REPLACE", "", reply, flags=re.S)
        lines, sets = re.findall(r"^LAUNCH (\d+):\s*(.+?)\s*;?\s*$", rest, re.M), re.findall(r"^SET (\w+)\s*=?\s*(\d+)\s*$", rest, re.M)
        if not (blocks or lines or sets): return None, "no change in the form asked for"
        for s, t in blocks:
            at = [k for k in kernels for _ in range(new[k].count(s))]
            if len(at) != 1: return None, f"a SEARCH text occurs {len(at)} times in the kernels, not once: {s.strip()[:80]!r}"
            new[at[0]] = new[at[0]].replace(s, t)
        for k in kernels:
            why = self.code(src, k, self.get(src, k), new[k])
            if why: return None, why
        names, calls = (lambda c: set(re.findall(r"[A-Za-z_]\w*", c))), (lambda c: set(re.findall(r"([A-Za-z_]\w*)\s*\(", c)))
        known = names(" ".join(self.get(src, k) for k in places)) | {"B", "nH", "nHC", "K4", "J", "mI", "mSI", "mE", "mTOPK", "gOUT", "aOUT", "gVH", "gLD", "aHD", "aQH", "aKVH", "true", "false"}
        for i, text in lines:
            if not 1 <= int(i) <= len(places): return None, f"there is no launch {i}"
            k = places[int(i) - 1]; name = k.split("@")[0]; was = self.get(src, k); m = re.fullmatch(name + r"\s*(<[^<>;]*>)?\s*(?:<<<|\()(.+?)(?:>>>|\))", text)
            if not m or not re.fullmatch(r"[\w\s+\-*/%(),]+", (m[1] or "<0>")[1:-1] + " " + m[2]): return None, f"launch {i} is not in the form {name}<...>(blocks, threads, shared bytes, s), with numbers, names and + - * / % only"
            a = m[2]; d = n = 0
            for c in a:
                d += {"(": 1, ")": -1}.get(c, 0); n += c == "," and d == 0
                if d < 0: break
            if d or n != 3 or not re.search(r",\s*s\s*$", a): return None, f"launch {i} needs blocks, threads, shared bytes and s"
            odd = (calls((m[1] or "") + a) - calls(was.split("<<<")[1])) | (names((m[1] or "") + a) - known)
            if odd: return None, f"launch {i} uses {', '.join(sorted(odd))}: only numbers and the names the launches already use"
            if bool(m[1]) != ("<" in was.split("<<<")[0]): return None, f"launch {i} needs the same template arguments as before, with other values if you like"
            new[k] = f"{name}{m[1] or ''}<<<{a}>>>"
        for n, v in sets:
            if n not in consts: return None, f"{n} is not a constant of this part"
            if not 0 <= int(v) <= 4096: return None, f"{n} {v} is out of range"
            new["=" + n] = str(int(v))
        new = {k: t for k, t in new.items() if TIGHT(t) != TIGHT(self.get(src, k))}
        return (new, None) if new else (None, "it changes nothing")

    def sign(self, src, new):
        """the same change to the same engine has the same sign, whatever its comments and spaces"""
        if self.of[0] != src: self.of = (src, hashlib.sha256(TIGHT(src).encode()).hexdigest())
        return hashlib.sha256((self.of[1] + json.dumps(sorted((k, TIGHT(t)) for k, t in new.items()))).encode()).hexdigest()[:16]

    def tried(self, src):
        """the attempts by their signs; the older ones name one kernel, and their signs are worked out from their answers"""
        r = {}
        for x in self.past():
            if x.get("sign"): r[x["sign"]] = x; continue
            part = next((p for p, v in PARTS.items() if x["kernel"] in v[0]), None); new = self.edit(src, part, x.get("reply") or "")[0] if part else None
            if new: r[self.sign(src, new)] = x
        return r

    def build(self, *a):
        BUILDING.append(1)                                       # from the moment it is asked for
        try:
            with ROOM_TO_BUILD: return self.build_(*a)
        finally: BUILDING.pop()

    def file(self, tag): return os.path.join(self.tree, "engine", f"self_{tag.replace(' ', '_')}.exe")

    def build_(self, src, tag, main=None):
        """main: another source that includes q4.cu (the server), built around this one"""
        tag = tag.replace(" ", "_")                              # a part is called "turn experts", and the compiler takes no file with a space in its name
        at = lambda n: os.path.join(self.tree, "engine", n); fs = self.split(src); mine = lambda n: f"self_{tag}.cu" if n == "q4.cu" else f"self_{tag}_{n}"; cu, exe, made = at(mine("q4.cu")), self.file(tag), []
        def ours(text): return re.sub(r'^#include "([\w.]+)"', lambda m: f'#include "{mine(m[1])}"' if m[1] in fs else m[0], text, flags=re.M)
        for n, text in fs.items(): made.append(at(mine(n))); open(made[-1], "w", encoding="utf-8", newline="").write(ours(text))
        if main:
            cu = at(f"self_{tag}_main.cu"); made.append(cu); open(cu, "w", encoding="utf-8", newline="").write(ours(open(at(main), encoding="utf-8", newline="").read()))
        if os.path.exists(exe): os.remove(exe)
        tmp = os.path.join(self.state, "tmp-" + tag); os.makedirs(tmp, exist_ok=True)
        vc = r'"C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>nul && '
        cmd = vc + f'"{os.environ["CUDA_PATH"]}\\bin\\nvcc.exe" -O3 -std=c++17 -arch=sm_120 ' + " ".join(self.flags) + f' -I engine -o "{exe}" "{cu}"' + (" ws2_32.lib" if main else "")
        j = self.live.job("build", named(exe), "the server with it" if main else "compiling the engine with it" if tag not in ("base", "line", "map") else "compiling")
        p = subprocess.Popen('cmd /s /c "' + cmd + '"', cwd=self.tree, env=dict(self.env, TMP=tmp, TEMP=tmp), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", creationflags=subprocess.IDLE_PRIORITY_CLASS if BUILDS else 0)
        if BUILDS: ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(int(p._handle)), ctypes.c_size_t((1 << min(4 * BUILDS, os.cpu_count())) - 1))      # what it starts inherits both
        said = p.communicate()[0]
        for x in (*made, exe[:-4] + ".exp", exe[:-4] + ".lib"):
            if os.path.exists(x): os.remove(x)
        self.live.done(j, os.path.exists(exe))
        if os.path.exists(exe): return exe, None
        err = []
        for l in said.splitlines():
            if "error" not in l: continue
            l = l.split("\\")[-1]; m = re.match(r"(self_[\w.]+)\((\d+)\)", l); n = next((n for n in fs if m and mine(n) == m[1]), None); ls = fs[n].splitlines() if n else []
            err.append(l + (f"\n  at: {ls[int(m[2]) - 1].strip()[:200]}" if n and int(m[2]) <= len(ls) else ""))
        return None, "\n".join(err[:6])[:2000] or "no output"

    # ---- the trial
    def out(self, exe, prompt, new, *more, **env):
        """what one run prints, or None if it hung or crashed; a pause drops it and it is done again"""
        while True:
            self.breath(); still(); j = self.live.job("run", named(exe), "each stage by itself" if "--profile" in more else "the step without: " + env["Q4_SKIP"] if "Q4_SKIP" in env else "steps", **({"skip": env["Q4_SKIP"]} if "Q4_SKIP" in env else {})); self.last = j; p = subprocess.Popen([exe, self.pack, "s4", "--tokens", prompt, "--new", str(new), "--ctx", "1024", *more], cwd=self.tree, env={**self.env, **env}, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, errors="replace", **proof.FAIR); end = time.time() + 90
            while True:
                try: out = p.communicate(timeout=0.3)[0]; self.live.done(j, p.returncode == 0); return out if p.returncode == 0 else None
                except subprocess.TimeoutExpired:
                    if self.up.is_set() and time.time() < end: continue
                    p.kill(); p.communicate(); self.live.done(j, False); break
            if self.up.is_set(): return None

    def run(self, exe, prompt, new, draft=False):
        """the tokens and the time of a token in microseconds"""
        out = (self.out(exe, prompt, new, "--drafter", self.drafter, "--draft", "8", Q4_RSLOTS="9") if draft else self.out(exe, prompt, new)) or ""
        g = re.search(r"^generated:(.*)$", out, re.M); u = re.search(r"([\d.]+) us/step mean", out); d = re.search(r"(\d+) tokens in ([\d.]+) ms", out)
        return (g.group(1).strip() if g else None), (1000 * float(d[2]) / int(d[1]) if draft and d else float(u[1]) if u else None)

    def alone(self, exe, stages):
        """the stages' own times in a step, each run by itself"""
        out = self.out(exe, PROMPTS[0], 24, "--profile") or ""
        return {s: float(m[1]) for s in stages for m in [re.search(r"^\s*" + re.escape(s) + r"\s+([\d.]+) us ", out, re.M)] if m}

    def map(self, src):
        """where the goal's time or memory goes. Measured once for a source and a goal"""
        g = self.goal; p, h = os.path.join(self.state, f"map-{g}.json"), hashlib.sha256(src.encode()).hexdigest()
        if os.path.exists(p):
            m = json.load(open(p, encoding="utf-8"))
            if m["of"] == h: return m
        self.live.set(phase="measuring where the " + ("memory" if g == "size" else "time") + " goes", stage="plan", active=None); exe, err = self.build(src, "map")
        if not exe: sys.exit("the engine does not build: " + err)
        self.breath(); self.stop()
        if g == "decode":                                        # every stage's own time, and what the step gains when it is left out
            names = re.findall(r"^stage: (.+?)\s*$", self.out(exe, PROMPTS[0], 2, Q4_SKIP="?") or "", re.M)
            def us(skip):
                m = re.search(r"([\d.]+) best", self.out(exe, PROMPTS[0], 200, Q4_SKIP=skip) or ""); j = self.last
                if m: self.live.done(j, True, t1=j["t1"], took=float(m[1]), of=len(names))
                return float(m[1]) if m else float("nan")
            whole = st.median(us("none") for _ in range(3)); alone = self.alone(exe, names); step = self.run(exe, PROMPTS[0], 400)[1]; stages = sorted(([s, whole - us(s), alone.get(s)] for s in names), key=lambda x: -x[1])
        elif g == "size":
            got = self.prover.memory(exe); lines = self.split(src)["q4.cu"].splitlines(); step = got and got[0]; stages = [[f"line {n}", mb, lines[n - 1].strip()[:700]] for n, mb in sorted(got[1], key=lambda x: -x[1])[:14]] if got else []
        else: step = st.median(self.prover.steps(exe, GOALS[g][1][0])[1] or [0]); stages = [[s, us, None] for s, us in self.prover.stages(exe, GOALS[g][1][0])]
        if not stages or not step: sys.exit("the map could not be measured")
        m = {"of": h, "step": step, "stages": stages}; os.remove(exe); json.dump(m, open(p, "w", encoding="utf-8"), ensure_ascii=False); log("the map is measured"); return m

    def chart(self, part):
        m, g = self.where, self.goal; here = lambda s: "   <- this part" if s in PARTS[part][1] else ""
        if g == "size": return f"What the engine keeps and works in beside its weights, at a context of 32K and launches of up to 4,096 columns: {m['step']:,.0f} MB. The lines of q4.cu that ask for the most, and what they say (B8 columns a launch, T8 columns a slice, NS streams, J = 8 B8 jobs):\n" + "\n".join(f"- {s}: {mb:,.0f} MB: {text}" for s, mb, text in m["stages"]) + "\n"
        if g != "decode": return f"The map of {UNIT[GOALS[g][1][0]]} ({m['step'] / 1000:.1f} ms, 30 DeltaNet and 10 attention layers), each stage by the card's own clock and all its launches together; here every stage waits for the one before, so the sum is longer:\n" + "\n".join(f"- {s}: {us / 1000:.2f} ms" + here(s) for s, us, _ in m["stages"]) + "\n"
        return (f"The map of one step ({m['step']:.0f} us, 30 DeltaNet and 10 attention layers; an empty kernel's launch is 0.35 us). For each stage: how much shorter the step gets when the stage is left out, "
                "and its time when it is run by itself with a full wait around it. The first is what it costs where it stands (some stages run beside each other, and leaving out the router's choice also leaves the experts without work):\n"
                + "\n".join(f"- {s}: {d:.0f} us in place, " + (f"{a:.0f} us alone" if a else "not timed alone") + here(s) for s, d, a in m["stages"]) + "\n")

    def proves(self, base, exe, runs, card, need, most, other=False):
        """is exe better than base by this session's goal, and no worse by the others? (held, the gain in per cent, in words). runs: the pairs there are, which it goes on from"""
        def tell(q):
            self.save(); self.keep_ses(); self.live.mark(card, laps=[p["b"] for p in q["pairs"]], base=[p["a"] for p in q["pairs"]], gain=q["gain"], gains=[p["gain"] for p in q["pairs"]], evidence=q["evidence"], need=q["need"], floor=q["floor"], unit=UNIT[q["metric"]], status=f"pair {len(q['pairs'])}, {UNIT[q['metric']]}: {q['gain']:+.2f} %, evidence {q['evidence']:.2g} of {need if q['floor'] > 0 else 20}")
        own = (REVIEW if self.goal == "review" else GOALS[self.goal])[1]; least = 0.15 if other else 0.05; said, won, gains = [], None, {}; a, b = self.prover.memory(base), self.prover.memory(exe)
        if not a or not b: return False, None, "the memory could not be measured"
        less = a[0] - b[0]; room = f"{abs(less):,.0f} MB {'less' if less >= 0 else 'more'} memory of {a[0]:,.0f}"
        if self.goal == "size":
            gain = 100 * less / a[0]
            if less < WORTH: return False, gain, f"{room}: not worth it"
        elif less < -SLACK: return False, None, f"it needs {room}"
        for m in own:
            q = proof.prove(self.prover, base, exe, m, least, need, most=most, ds=runs[m], tell=tell, other=other); said.append(proof.words(q)); gains[m] = q["gain"]
            if q["state"] == "proven": won = m; break
            if q["state"] != "not proven" and (q["state"] != "not faster" or q["gain"] < -0.3): break
        if own and not won: return False, gains[own[0]], "; ".join(said)
        said = said[-1:]
        for m in UNIT:                                           # everything else the engine does: not slower
            if m == won: continue
            q = proof.prove(self.prover, base, exe, m, -0.3, 20, most=most, ds=runs[m], tell=tell, other=other); said.append(proof.words(q))
            if q["state"] != "proven": return False, gains.get(won, 0.0), "; ".join(said)
        return True, gain if self.goal == "size" else gains[won], "; ".join(said + [room] if abs(less) >= 1 else said)

    def worth(self, base, exe):
        """a change that says other things: what it would win, in one look"""
        if self.goal == "size":
            a, b = self.prover.memory(base), self.prover.memory(exe); return (100 * (a[0] - b[0]) / a[0], f"{a[0] - b[0]:,.0f} MB less") if a and b else (0.0, "")
        m = {"decode": "plain"}.get(self.goal, GOALS[self.goal][1][0]); n, d = proof.LEAST[m], []           # drafts are other drafts when the text is another: only a plain step compares
        for _ in range(2):
            a, b = self.prover.steps(base, m)[1], self.prover.steps(exe, m)[1]
            if min(len(a), len(b)) < n: return 0.0, ""
            d.append(100 * (1 - st.median(b) / st.median(a)))
        return min(d), f"{UNIT[m]} {min(d):+.2f} %"

    def replies(self):
        r = []
        for q in ("Write a Python function that merges two sorted lists.", "Explain in five sentences why the sky is blue."):
            b = {"messages": [{"role": "user", "content": q}], "max_tokens": 300, "enable_thinking": False}
            x = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
            r.append(x)
        one = lambda x: json.load(urllib.request.urlopen(x, timeout=120))["choices"][0]["message"]["content"]
        with cf.ThreadPoolExecutor(self.width) as many: return [one(x) for x in r] + list(many.map(one, r * (self.width // 2)))     # alone with drafts, then all slots at once

    def adopt(self, src, other=False):
        """the server built with the change, taken into use if it answers as the one before; else the old one stays"""
        now, prev = (os.path.join(self.tree, "engine", x) for x in ("serve-self.exe", "serve-self-prev.exe"))
        exe, err = self.build(src, "server", "serve_q4.cu")
        if not exe: return "the server does not build with it: " + err
        self.serve(); want = self.replies(); self.stop()
        os.replace(now, prev); os.replace(exe, now); why = None
        try: self.serve(); got = self.replies(); why = None if got == want or other and all(len(x) > 100 for x in got) else "the server's replies change with it"
        except (SystemExit, OSError) as e: why = f"the server does not run with it: {e}"
        self.stop()
        if why: os.replace(prev, now)
        return why

    def part(self, src, c):
        """what the model is shown of a part"""
        k = c["kernel"]; kernels, _, consts = PARTS[k]; q = f"The goal of this session: {GOALS[self.goal][2]}.\n\n" + ("The kernels of this part:\n\n" + "\n\n".join(self.get(src, x) for x in kernels) + "\n" if kernels else "This part has no kernel to change, only constants.\n")
        if self.launches(k): q += "\nTheir launches in a step, (blocks, threads, shared bytes, stream):\n" + "\n".join(f"LAUNCH {i}: " + self.get(src, x).replace("<<<", "(").replace(">>>", ")") for i, x in enumerate(self.launches(k), 1)) + "\n"
        elif kernels: q += "\nThis part has no LAUNCH that can be changed: the host works out its blocks and warps" + (" from the constants, which SET changes.\n" if consts else ".\n")
        if consts: q += "\nConstants:\n" + "\n".join(f"{x} = {self.get(src, '=' + x)}" for x in consts) + "\n"
        if k in ("products", "experts"): q += "\nIts launch is laid out by the host: RW * SL warps a block, SL = min(K / 512, " + ("Q4_SLMAX), RW = max(1, Q4_MMW / SL)" if k == "products" else "4), RW = max(1, Q4_MXW / SL)") + ", one block for every RW * 16 rows.\n"
        if k.startswith("chat"): q += CHAT
        q += "\nThe sizes everything is built with: " + " ".join(x[2:] for x in self.flags if x.startswith("-DQ4_")) + "\n\n" + self.chart(k); logs = [x["log"] for x in self.sessions() if x.get("goal", "decode") == self.goal][-2:]; old = self.past(k)
        if logs: q += "\nThe logs of the last sessions:\n" + "\n\n".join(logs)[-3500:] + "\n"
        if old: q += "\nAlready tried on this part; the same change is refused:\n" + "\n".join(f"- {x['idea'][:260]} RESULT: {x['verdict']}" for x in old[-12:]) + "\n"
        seen = [f"- {e['idea'][:260]} RESULT: {e['result']}" for x in old[-4:] for e in x.get("exps", []) if e.get("result")]
        return q + ("\nExperiments of earlier rounds:\n" + "\n".join(seen) + "\n" if seen else "")

    def explore(self, src, c):
        """the experiments the model orders before it proposes"""
        k = c["kernel"]; exps = c.get("ordered", [])
        while c.get("orders", 0) < 2:
            q = self.part(src, c) + (f"\nYour last answer was:\n{c['order'][-3000:]}\n\n" + "\n".join(f"Refused: {e['idea'][:200]}: {e['result'][9:]}" for e in exps if not e["new"]) + "\nCorrect only what was refused.\n" if c.get("order") else "")
            r, u, reads = self.ask(k, c, q, EXPLORE); good = [e for e in exps if e["new"]]; exps = list(good)
            for t in re.split(r"^EXPERIMENT:", r, flags=re.M)[1:3 - len(good)]:
                new, why = self.edit(src, k, t); exps.append({"idea": (t.strip().splitlines() or ["not said"])[0][:600], "new": new, "result": "refused: " + why if why else None})
            for e in exps:
                if not e["new"]: self.live.add(k, "bad", e["result"])
            with self.mx: c.update(ordered=exps, order=r, orders=c.get("orders", 0) + 1, reads=c.get("reads", []) + reads)
            if exps and all(e["new"] for e in exps): break
        with self.mx: c["exps"] = exps; c.pop("ordered", None); c.pop("order", None)
        log(f"  {k}: {len(exps)} experiments" + "".join(f"\n      {e['idea'][:120]}" + (f" [{e['result'][:90]}]" if e["result"] else "") for e in exps))
        self.live.mark(k, status="waiting for its experiments" if any(e["new"] for e in exps) else "no experiment")
        self.save()

    def experiments(self, n, src, state, pool, file):
        """what was ordered is built, then timed against the engine as it is"""
        todo = [(k, i, e) for k, c in state.items() for i, e in enumerate(c["exps"]) if e["new"] and not e["result"]]
        if not todo: return
        self.live.set(phase=f"round {n}: building {len(todo)} experiments", stage="plan", active=None); bexe = file("base")
        b = None if self.ck.get("base") and os.path.exists(bexe) else pool.submit(self.build, src, "base")
        jobs = [pool.submit(self.build, self.put(src, e["new"]), f"{k}_x{i}") for k, i, e in todo]; built = [j.result() for j in jobs]
        if b and not b.result()[0]: sys.exit("the baseline does not build: " + b.result()[1])
        self.ck["base"] = True; self.save()
        self.breath(); self.stop(); self.live.set(phase=f"round {n}: running {len(todo)} experiments"); look = self.look_decode if self.goal == "decode" else self.look; first = look(bexe, [s for k in state for s in PARTS[k][1]] if state else [])
        if not first: sys.exit("the baseline does not run")
        for (k, i, e), (exe, err) in zip(todo, built):
            self.live.put(active=k); self.live.mark(k, status="running its experiment")
            if not exe: e["result"] = "does not build: " + err[:300]
            else: now = look(exe, PARTS[k][1], first); e["result"] = now or "crashed or hung"; os.remove(exe)
            self.live.add(k, "good" if exe else "bad", f"Experiment: {e['idea']}\n{e['result']}"); self.live.mark(k, status="its experiments are done"); log(f"  {k} experiment: {e['result'][:170]}"); self.save()

    def look_decode(self, exe, stages, first=None):
        """one look at a step and at launches with drafts: the engine as it is (no first), or in words what another one does beside it, which runs again right after"""
        (got, step), (talk, now) = self.prover.steps(exe, "plain", 0, 400), self.prover.steps(exe, "chat")
        if not got or not talk: return None
        t = self.alone(exe, stages)
        if not first: return {"exe": exe, "got": got, "talk": talk, "own": t}
        (_, was), (_, then) = self.prover.steps(first["exe"], "plain", 0, 400), self.prover.steps(first["exe"], "chat"); same = got == first["got"], talk == first["talk"]
        def against(a, b, same, m): return f"{st.median(b):.0f} us against {st.median(a):.0f} (" + (f"{proof.step_by_step(a, b):+.2f} % speed, one pair, the noise is {proof.NOISE[m]} %)" if same else "other tokens)")
        return f"a step {against(was, step, same[0], 'plain')}, a launch with drafts {against(then, now, same[1], 'chat')}, the tokens " + ("stay the same" if all(same) else "change") + ("; alone: " if t else "") + ", ".join(f"{s} {v:.0f} us (was {first['own'].get(s, 0):.0f})" for s, v in t.items())

    def look(self, exe, stages, first=None):
        """the same for a long prompt, a next turn or the memory"""
        m = (GOALS[self.goal][1] or ("prefill",))[0]; got, now = self.prover.steps(exe, m); mem = self.prover.memory(exe) if got else None
        if not mem: return None
        t = {} if self.goal == "size" else {s: us for s, us in self.prover.stages(exe, m) if s in stages}
        if not first: return {"exe": exe, "got": got, "own": t, "mem": mem[0]}
        was = self.prover.steps(first["exe"], m)[1]
        return (f"{UNIT[m]} {st.median(now) / 1000:.2f} ms against {st.median(was) / 1000:.2f} ({proof.step_by_step(was, now):+.2f} % speed, one pair, the noise is {proof.NOISE[m]} %), memory {mem[0]:,.0f} MB against {first['mem']:,.0f}, the tokens "
                + ("stay the same" if got == first["got"] else "change") + ("; by stage: " if t else "") + ", ".join(f"{s} {v / 1000:.2f} ms (was {first['own'].get(s, 0) / 1000:.2f})" for s, v in t.items()))

    def propose(self, n, src, c, attempt):
        """one part's change: asked for, checked by the rules, and noted"""
        k = c["kernel"]; q = self.part(src, c)
        if c["exps"]: q += "\nYour experiments just now:\n" + "\n".join(f"- {e['idea']} RESULT: {e['result']}" for e in c["exps"]) + "\n"
        if c["errors"]: q += f"\nYour last answer was:\n{c['reply'][-3000:]}\n\n" + (f"The compiler refused it: {c['errors'][-1]}\nThe idea has not been measured yet, so do not give it up: find what is wrong and answer with the whole corrected change. A kernel sees only its own arguments, the constants and the helpers." if "not build" in c["errors"][-1] else f"It was refused: {c['errors'][-1]}\nCorrect it, or propose another change.") + "\n"
        r, u, reads = self.ask(k, c, q); m = re.search(r"IDEA:\s*(.+)", r); new, why = self.edit(src, k, r); sign = None
        if new:
            with self.mx: sign = self.sign(src, new); same = self.known.get(sign)
            if same: new, why = None, f"this very change was tried before, with the result: {same['verdict']}. Propose a different one"
        with self.mx:
            c.update(reads=c.get("reads", []) + reads, reply=r, prompt=q, tries=attempt + 1, idea=(m.group(1) if m else "no idea given").strip()[:900])
            if why: c["errors"].append(why)
            else: c["new"], c["sign"] = new, sign
        log(f"  {k} try {attempt + 1}: {u['completion_tokens']} tokens - {c['idea'][:110]}" + (f" [refused: {why[:90]}]" if why else ""))
        self.live.mark(k, idea=c["idea"], status="refused" if why else "waiting for the build")
        if why: self.live.add(k, "bad", "refused: " + why)
        self.save()

    def round(self, n, count):
        """one round, or the rest of it: every step looks at what the checkpoint has already"""
        src = self.source(); ck = None
        if os.path.exists(self.ckpt):
            ck = json.load(open(self.ckpt, encoding="utf-8"))
            if ck.get("src") != src or ck.get("n") != n or ck.get("session") != self.ses["id"]: ck = None    # the engine has changed under it: the round starts over
        if not ck:
            picks = sorted(GOALS[self.goal][0], key=lambda k: sum(x["kernel"] == k for x in self.past()))[:count]
            ck = {"n": n, "session": self.ses["id"], "src": src, "state": {k: {"kernel": k, "stage": ", ".join(PARTS[k][1]), "errors": [], "tries": 0} for k in picks}, "want": None, "pairs": {}, "cards": [], "tokens": 0, "secs": 0, "peak": 0}
        self.ck = ck; state = ck["state"]; self.known = self.tried(src); file = self.file
        self.live.set(round=n, cards=ck["cards"], tokens=ck["tokens"], secs=ck["secs"], peak=ck["peak"], active=None, stage="plan", phase=f"round {n}: starting the engine"); self.where = self.map(src); self.live.set(map={"step": self.where["step"], "stages": [[s, v] for s, v, _ in self.where["stages"] if v == v], "unit": "MB" if self.goal == "size" else "us"}, own={k: PARTS[k][1] for k in state})
        ready = lambda c: c.get("built") and os.path.exists(file(c["kernel"]))
        def asked(fn, turn, left):
            """the model works on several parts at once; if the engine stops answering it is started again, and each talk goes on at the turn it had reached"""
            for k in turn:
                if not any(x["kernel"] == k for x in self.live.s["cards"]): self.live.card(k, state[k]["stage"])
            for again in range(3):
                if self.server is None: self.serve()
                with cf.ThreadPoolExecutor(self.width) as talks:
                    fs = [talks.submit(fn, state[k]) for k in turn if left(state[k])]
                    try: self.wait(fs); return
                    except (OSError, http.client.HTTPException) as e: log(f"  the engine stopped answering: {e!r}")
                self.stop()
            sys.exit("the engine keeps failing: see server.log")
        with cf.ThreadPoolExecutor(9) as pool:
            turn = [k for k, c in state.items() if "exps" not in c]
            if turn: self.live.set(phase=f"round {n}: the model orders experiments on {len(turn)} parts at once", stage="plan"); asked(lambda c: self.explore(src, c), turn, lambda c: "exps" not in c)
            self.experiments(n, src, state, pool, file)
            base = None if os.path.exists(file("base")) and ck.get("base") else pool.submit(self.build, src, "base")
            for attempt in range(TRIES):
                turn = [k for k, c in state.items() if not c.get("new") and c["tries"] <= attempt]
                if turn:
                    self.live.set(phase=f"round {n}: the model works on {len(turn)} parts at once" + (f", try {attempt + 1}" if attempt else ""), stage="think", active=None)
                    asked(lambda c: self.propose(n, src, c, attempt), turn, lambda c: c["tries"] <= attempt)
                jobs = {k: pool.submit(self.build, self.put(src, c["new"]), k) for k, c in state.items() if c.get("new") and not ready(c)}
                if jobs: self.live.set(phase=f"round {n}: building", stage="build", active=None)
                for k, j in jobs.items():
                    exe, err = j.result(); c = state[k]
                    if exe: c["built"] = True; self.live.add(k, "good", "it builds"); self.live.mark(k, status="built")
                    else: c.pop("new"); c.pop("sign"); c["errors"].append("it does not build:\n" + err); self.live.add(k, "bad", c["errors"][-1]); self.live.mark(k, status="did not build"); log(f"  {k}: does not build: {err.splitlines()[0][:140]}")
                    self.save()
                if all(ready(c) for c in state.values()): break
            if base:
                exe, err = base.result()
                if not exe: sys.exit("the baseline does not build: " + err)
                ck["base"] = True; self.save()
        self.breath(); self.stop(); bexe = file("base")
        self.live.set(phase=f"round {n}: checking that the tokens stay the same (the chat is away while the card is used)", stage="check")
        if not ck["want"]:
            want = self.prover.checks(bexe)
            if None in want or len(want) < 9: sys.exit("the baseline does not run")
            if len(set(want[6:])) > 1: sys.exit("the widths of a prompt do not agree")
            ck["want"] = want; self.save()
        for k, c in state.items():
            if "same" in c: continue
            if not ready(c): c["same"] = False; c["verdict"] = "never built"; continue
            self.live.put(active=k); self.live.mark(k, status="checking its tokens"); got = self.prover.checks(file(k), ck["want"]); c["same"] = got == ck["want"]
            if c["same"]: self.live.add(k, "good", f"the same tokens in all {len(got)} checks"); self.live.mark(k, status="same tokens")
            else:
                c["verdict"] = "crashed or hung" if None in got else "changed the tokens"
                if None not in got:
                    c["would"], what = self.worth(bexe, file(k))
                    if c["would"] > 1: why = self.falls(bexe, file(k)); c["verdict"] += f", with {what}" + (f", but {why}" if why else ": in the group for the next review"); why or self.collect(n, src, c)
                self.live.add(k, "bad", c["verdict"]); self.live.mark(k, status=c["verdict"])
            self.save()
        b = ck["plain"] = ck.get("plain") or (self.run(bexe, PROMPTS[0], 400)[1] if self.goal == "decode" else self.where["step"]); self.save(); self.live.set(stage="time", **({"base_us": b} if self.goal == "decode" else {})); near = self.ses.setdefault("near", [])
        near[:] = [x for x in near if x["of"] == self.sign(src, {})]
        def judge(k, c, exe):
            self.live.set(phase=f"round {n}: is {k} better? Pairs until it is proven, or not worth going on", active=k); runs = ck["pairs"].setdefault(k, {m: [] for m in UNIT})
            c["held"], c["gain"], said = self.proves(bexe, exe, runs, k, 200, 40); c.update(proof=runs, base_us=[b], confirm=[[p[x] for p in runs[(GOALS[self.goal][1] or ("chat",))[0]]] for x in "ab"], verdict=f"same tokens, {said}" + (": held" if c["held"] else "")); self.save()
        for k in [k for k, c in state.items() if c["same"] and "verdict" not in c]:
            c = state[k]; judge(k, c, file(k))
            if not c["held"] and GOALS[self.goal][1] and (c["gain"] or 0) > 0.05 and len(c["proof"][GOALS[self.goal][1][0]]) >= 3: near[:] = [x for x in near if x["kernel"] != k] + [{"kernel": k, "round": n, "gain": c["gain"], "idea": c["idea"], "new": c["new"], "of": self.sign(src, {})}]; self.keep_ses()
        # small gains that could not be proven one by one, as one engine
        if any(x["round"] == n for x in near) and not any(c.get("held") for c in state.values()) and "together" not in state:
            new, who = {}, []
            for x in sorted(near, key=lambda x: -x["gain"]):
                if not set(new) & set(x["new"]): new.update(x["new"]); who.append(x)
            sign = self.sign(src, new)
            if len(who) > 1 and sign not in self.known:
                c = {"kernel": "together", "stage": ", ".join(x["kernel"] for x in who), "idea": "Small gains as one change: " + "; ".join(f"{x['kernel']} ({x['gain']:+.2f} %): {x['idea'][:200]}" for x in who), "new": new, "sign": sign, "exps": [], "errors": [], "tries": 0}
                self.live.card("together", c["stage"]); self.live.mark("together", idea=c["idea"], status="being built"); exe, err = self.build(self.put(src, new), "together")
                got = self.prover.checks(exe, ck["want"]) if exe else None; c["same"] = got == ck["want"]
                if c["same"]: judge("together", c, exe)
                else: c["verdict"] = "together they do not build" if not exe else "crashed or hung" if None in got else "changed the tokens"
                state["together"] = c; self.save()
        now = src
        for k, c in state.items():
            if not c.get("held"): continue
            now = self.put(now, c["new"]); self.ses["held"].append({"kernel": k, "round": n, "idea": c["idea"], "gain": c["gain"], "new": c["new"], "verdict": c["verdict"], "proof": c["proof"]}); self.write(now)
            self.commit(f"{k}: {c['idea']}\n\nProposed by the served Qwen4 35B-A3B: {c['verdict']}.", *self.names())
        with open(self.journal, "a", encoding="utf-8") as f:
            for k, c in state.items():
                x = {q: v for q, v in c.items() if q not in ("built", "same", "tries", "talk")}; x.update(round=n, session=self.ses["id"], goal=self.goal, time=time.strftime("%Y-%m-%d %H:%M"))
                f.write(json.dumps(x, ensure_ascii=False) + "\n"); log(f"  {k}: {c['verdict']}")
        for k, c in state.items():
            self.live.add(k, "kept" if c.get("held") else "verdict", c["verdict"]); self.live.mark(k, status="held" if c.get("held") else "did not go on", gain=c.get("gain"), verdict=c["verdict"])
            if os.path.exists(file(k)): os.remove(file(k))
        self.ses["done"] += 1; self.keep_ses(); os.remove(self.ckpt); os.remove(bexe); log(f"round {n}: baseline {b:.1f}")

    # ---- the group: changes that are faster and say other things, and the session that measures them
    def pool(self):
        p = os.path.join(self.state, "pool.json"); return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else []

    def keep_pool(self, x):
        p = os.path.join(self.state, "pool.json"); json.dump(x, open(p + ".new", "w", encoding="utf-8"), ensure_ascii=False); os.replace(p + ".new", p); self.live.set(pool=self.shown())

    def shown(self): return [{k: x.get(k) for k in ("id", "kernel", "idea", "would", "session", "round", "state", "why")} for x in self.pool()]

    def falls(self, base, exe):
        """a quick look at a change that says other things: None, or how its text falls apart"""
        for draft, what in ((True, "a reply with drafts"), (False, "plain steps")):
            a, b = (self.prover.told("the text foretold, " + what, self.prover.foretells, x, 256, draft) for x in (base, exe))
            if not a: sys.exit("the engine as it is cannot be scored")
            if not b: return f"it crashes in {what}"
            d = proof.worse(a, b)[0]
            if d > proof.FALLS: return f"its text falls apart in {what}: {d:+.2f} nats a token"
        if self.goal in ("prefill", "cache"):                    # what is scored is written after the reading, so work that a launch of one width leaves out shows only faintly there
            a, b = (self.prover.told(f"the text foretold, read {w:,} at a time", self.prover.foretells, exe, w) for w in (256, 4096))
            if not a or not b: return "it crashes reading a text"
            n = sum(x != y for x, y in zip(a, b))
            if n: return f"a text read 256 at a time and one read 4,096 at a time no longer give the same numbers ({n} of {len(a)} positions), so a launch of one width does other work than it should: an error in the change, not another rounding"
        return None

    def collect(self, n, src, c):
        """into the group, with the source it was made from"""
        x = self.pool(); x.append({"id": max([y["id"] for y in x], default=0) + 1, "time": time.strftime("%Y-%m-%d %H:%M"), "session": self.ses["id"], "round": n, "goal": self.goal, "kernel": c["kernel"], "idea": c["idea"], "would": c["would"], "new": c["new"], "was": {k: self.get(src, k) for k in c["new"]}, "state": "waiting", "why": None}); self.keep_pool(x)

    def decide(self, yes):
        """the answer to a review that is done; False if none waits"""
        if not isinstance(yes, bool) or not self.live.s["result"] or not self.live.s["result"].get("waits") or yes and not self.live.s["result"]["passed"]: return False
        self.said = yes; return True

    def measured(self, tag, exe, start):
        """how an engine's quality stands against the engine the group began from: (None or why not, the figures)"""
        r = {}; say = self.prover.told
        for name, fn, args in (("reply", self.prover.foretells, ()), ("steps", self.prover.foretells, (256, False)), ("float", self.prover.distance, ())):
            got = say({"reply": "a text foretold, as a reply with drafts", "steps": "a text foretold, by plain steps", "float": "held against the model in floating point"}[name], fn, exe, *args)
            if not got: return "it crashed", r
            if name not in start: start[name] = got
            m, e = proof.worse(start[name], got, 32 if name == "float" else 64); kind = "kl" if name == "float" else "nats"
            r[name] = {"was": st.mean(x[0] for x in start[name]), "now": st.mean(x[0] for x in got), "worse": m, "error": e, "room": proof.ROOM[kind], "n": len(got)}; self.live.mark(tag, quality=dict(r))
            if m > proof.FALLS: return f"its text falls apart: {m:+.2f} nats a token", r
            if m + proof.SURE * e > proof.ROOM[kind]: return f"not shown to be as good: {m:+.4f} with an error of {e:.4f}, where {proof.ROOM[kind]} may be lost ({ {'reply': 'as a reply with drafts', 'steps': 'by plain steps', 'float': 'against the model in floating point'}[name]})", r
        return None, r

    def glance(self, base, exe):
        """a few pairs of replies with drafts and of plain steps: (the better gain, why it is not worth more time or None). What passes is timed anew"""
        d = {}
        for m in ("chat", "plain"):
            q = proof.prove(self.prover, base, exe, m, 0.0, 1e9, least=4, most=4, other=True)
            if not q["pairs"]: return 0.0, f"{q['state']} ({UNIT[m]})"
            d[m] = q["gain"]
        best = max(d.values()); return best, None if best >= 0.05 and min(d.values()) > -0.3 else "not faster: " + ", ".join(f"{UNIT[m]} {g:+.2f} %" for m, g in d.items())

    def review(self):
        """the group measured: every change by itself, then those that passed as one engine; then a person says yes or no"""
        s = self.ses; R = s.setdefault("review", {"each": {}, "sets": {}}); src = s["src"]; todo = [x for x in self.pool() if x["state"] == "waiting" or str(x["id"]) in R["each"]]
        if not all(os.path.exists(os.path.join(self.prover.ref, x)) for x in ("docs.txt", "reference.npy")): sys.exit("there is no reference in the state folder's quality: docs.txt and reference.npy")
        names = {}
        for x in todo: names[x["id"]] = x["kernel"] + (f" ({x['round']})" if sum(y["kernel"] == x["kernel"] for y in todo) > 1 else "")
        self.live.set(session=s["id"], goal="review", rounds=1, round=0, first=0, cards=[], result=None, active=None, stage="build", phase="the review: building", own={names[x["id"]]: PARTS[x["kernel"]][1] if x["kernel"] in PARTS else [] for x in todo})
        for x in todo: self.live.card(names[x["id"]], ", ".join(PARTS[x["kernel"]][1]) if x["kernel"] in PARTS else ""); self.live.mark(names[x["id"]], idea=x["idea"], status="waits for its turn")
        start_at = os.path.join(self.state, "quality", "start.json"); start = json.load(open(start_at)) if os.path.exists(start_at) else {}; fixed = bool(start)
        self.breath(); self.stop(); file = self.file
        def made(tag, text):
            if os.path.exists(file(tag)) and R.get("built", {}).get(tag) == self.sign(text, {}): return file(tag), None
            exe, err = self.build(text, tag)
            if exe: R.setdefault("built", {})[tag] = self.sign(text, {}); self.keep_ses()
            return exe, err
        texts = {"base": src, **{f"p{x['id']}": self.put(src, x["new"]) for x in todo if str(x["id"]) not in R["each"] and all(self.get(src, k) == v for k, v in x["was"].items())}}
        signs, failed = {t: self.sign(x, {}) for t, x in texts.items()}, {}; new = [t for t in texts if not (os.path.exists(file(t)) and R.get("built", {}).get(t) == signs[t])]
        if new:                                                  # all at once, before anything is measured
            self.live.set(phase=f"the review: building {len(new)} engines")
            with cf.ThreadPoolExecutor(9) as pool: got = dict(zip(new, pool.map(lambda t: self.build(texts[t], t), new)))
            for t, (exe, err) in got.items():
                if exe: R.setdefault("built", {})[t] = signs[t]
                else: failed[t] = err
            self.keep_ses()
        base = None if "base" in failed else file("base")
        if not base: sys.exit("the engine as it is does not build: " + failed["base"])
        if not fixed:
            self.live.set(phase="the review: the engine as it is is measured first", stage="check"); self.live.card("the engine as it is", "what the group is held against"); why, _ = self.measured("the engine as it is", base, start)
            if why == "it crashed": sys.exit("the engine as it is cannot be scored")
            json.dump(start, open(start_at, "w")); self.live.mark("the engine as it is", status="the mark to hold to")
        for x in todo:                                           # by itself: does its text hold together, and is it as good?
            i, name = str(x["id"]), names[x["id"]]
            if i in R["each"]: e = R["each"][i]; x["would"] = e["would"]; self.live.mark(name, status=e["why"] or "as good by itself", quality=e["quality"]); continue
            why, q = None, {}; self.live.set(active=name, stage="build", phase=f"the review: {name} by itself"); self.live.mark(name, status="its turn")
            if any(self.get(src, k) != v for k, v in x["was"].items()): why = "the engine has changed there since"
            else:
                exe = None if f"p{i}" in failed else file(f"p{i}"); self.live.set(stage="check")
                if not exe: why = "it does not build"
                else: self.live.mark(name, status="its quality is measured"); why, q = self.measured(name, exe, start)
                if not why: self.live.mark(name, status="a quick look at its speed"); x["would"], why = self.glance(base, exe)
                if exe: os.remove(exe)
            R["each"][i] = {"why": why, "quality": q, "would": x["would"]}; self.keep_ses(); self.live.add(name, "bad" if why else "good", why or "as good by itself"); self.live.mark(name, status=why or "as good by itself"); log(f"  review, {name}: {why or 'as good by itself'}")
        good = sorted((x for x in todo if not R["each"][str(x["id"])]["why"]), key=lambda x: -x["would"]); whole, used = [], set()
        for x in good:
            if not used & set(x["new"]): whole.append(x); used |= set(x["new"])
        n, sets, res = len(whole), [whole], None                 # all of them; all but one where they are few, else the better half and so on; the best three alone
        if 2 < n < 6: sets += [whole[:i] + whole[i + 1:] for i in reversed(range(n))]
        while n > 5: n = (n + 1) // 2; sets.append(whole[:n])
        sets += [[x] for x in whole[:3] if len(whole) > 1]
        for g in (x for x in sets if x):
            ids = ",".join(str(x["id"]) for x in g); card = "together" if len(g) > 1 else names[g[0]["id"]] + " alone"; r = R["sets"].get(ids)
            if r is None or r.get("half"):
                r = R["sets"].setdefault(ids, {"half": True, "pairs": {m: [] for m in UNIT}}); text = src
                for x in g: text = self.put(text, x["new"])
                self.live.set(active=card, stage="build", phase="the review: " + (f"{len(g)} changes as one engine" if len(g) > 1 else card)); self.live.card(card, ", ".join(x["kernel"] for x in g)); self.live.mark(card, idea="; ".join(f"{x['kernel']}: {x['idea']}" for x in g), status="being built"); self.live.s["own"][card] = [y for x in g for y in (PARTS[x["kernel"]][1] if x["kernel"] in PARTS else [])]; self.live.set(own=self.live.s["own"])
                exe, err = made("review", text); why = None if exe else "it does not build"
                if not why and "voice" not in r: self.live.set(stage="check"); self.live.mark(card, status="does it say the same whichever way it is run?"); r["voice"] = self.prover.told("the same in every way?", self.prover.one_voice, exe); self.keep_ses()
                why = why or r.get("voice")
                if not why and "quality" not in r: self.live.mark(card, status="its quality is measured"); r["bad"], r["quality"] = self.measured(card, exe, start); self.keep_ses()
                why = why or r.get("bad")
                if not why and "checks" not in r:
                    self.live.mark(card, status="the nine uses"); got = self.prover.checks(exe); r["checks"] = "it crashed in one of the nine uses" if None in got or len(got) < 9 else "a prompt's width changes the reply" if len(set(got[6:])) > 1 else None; self.keep_ses()
                why = why or r.get("checks")
                if not why and "launches" not in r: r["launches"] = [sum(len(self.prover.told("the same text written with drafts", self.prover.written, x, i) or ()) for i in (0, 1)) for x in (base, exe)]; self.keep_ses()
                if not why and (not all(r["launches"]) or r["launches"][1] > 1.005 * r["launches"][0]): why = f"the drafts hold less often: {r['launches'][1]} launches for a text that took {r['launches'][0]}"
                if not why:
                    self.live.set(stage="time", phase=f"the review: is {card} faster, and slower nowhere?"); a, b = self.prover.memory(base), self.prover.memory(exe); r["memory"] = [a and a[0], b and b[0]]
                    ok, r["gain"], r["said"] = self.proves(base, exe, r["pairs"], card, 1000, 60, other=True); why = None if ok else r["said"]
                r.pop("half"); r["why"] = why; r["names"] = [names[x["id"]] for x in g]; r["ids"] = [x["id"] for x in g]; self.keep_ses(); self.live.add(card, "bad" if why else "good", why or r["said"]); self.live.mark(card, status=why or "passed everything"); log(f"  review, {card}: {why or 'passed everything: ' + r['said']}")
                if exe and why: os.remove(exe)
            if not r["why"]: res = r; break
        fails = [{"name": names[x["id"]], "why": R["each"][str(x["id"])]["why"]} for x in todo if R["each"][str(x["id"])]["why"]] + ([] if res else [{"name": " + ".join(r["names"]), "why": r["why"]} for r in R["sets"].values()])
        speed = {m: {"was": st.median(p["a"] for p in ps), "now": st.median(p["b"] for p in ps), "gain": st.median(p["gain"] for p in ps), "pairs": len(ps), "unit": UNIT[m]} for m, ps in (res or {"pairs": {}})["pairs"].items() if ps}
        out = {"passed": bool(res), "waits": True, "names": res["names"] if res else [], "gain": res and res["gain"], "said": res and res["said"], "quality": res and res["quality"], "speed": speed, "memory": res and res["memory"], "launches": res and res["launches"], "fails": fails}
        s["result"] = out; self.keep_ses(); self.stop(); self.lock(False); self.up.clear(); self.said = None; self.live.set(result=out, stage="adopt", active=None, phase="the review is done: " + ("it waits for your approval" if res else "nothing passed"))
        log("the review is done: " + ("waits for approval: " + ", ".join(out["names"]) if res else "nothing passed"))
        while res and self.said is None: time.sleep(0.2)
        yes, why = bool(res and self.said), None
        if yes:
            self.go.set(); self.live.set(result=dict(out, waits=False), phase="the review: the server is built with what was approved"); self.breath(); text = src
            for x in todo:
                if x["id"] in res["ids"]: text = self.put(text, x["new"])
            why = self.adopt(text, True)
            if why is None: self.write(text); open(os.path.join(self.state, "server-of"), "w").write(hashlib.sha256(text.encode()).hexdigest())
        took = yes and why is None; end = f"Taken in after a review and a person's approval: {', '.join(out['names'])}, {out['gain']:+.2f} % speed, other words of the same quality ({out['said']})." if took else "Nothing taken in: " + (why or ("a person said no" if res else "nothing in the group passed the review")) + "."
        left = []                                                # what was measured leaves the group; what was never part of a verdict waits on
        for x in self.pool():
            e = R["each"].get(str(x["id"]))
            if e is None: left.append(x); continue
            x["state"], x["why"] = ("taken in", None) if took and x["id"] in res["ids"] else ("failed", e["why"]) if e["why"] else ("turned down", "a person said no") if res and x["id"] in res["ids"] and not why else ("waiting", None) if why else ("failed", next((r["why"] for r in R["sets"].values() if r["why"] and x["id"] in r["ids"]), "another change of the same code was better")); left.append(x)
        name = f"selfwork/session-{s['id']:02d}.md"; os.makedirs(os.path.join(self.tree, "selfwork"), exist_ok=True); fig = lambda q: "; ".join(f"{k}: {v['was']:.4f} to {v['now']:.4f}, worse by {v['worse']:+.4f} with an error of {v['error']:.4f}" for k, v in (q or {}).items())
        open(os.path.join(self.tree, name), "w", encoding="utf-8", newline="\n").write(f"# Session {s['id']}: review\n\n{s['began']} to {time.strftime('%Y-%m-%d %H:%M')}, {len(todo)} changes in the group.\n{end}\n\n## By itself\n\n" + "\n".join(f"- {names[x['id']]}: {x['idea']} **{R['each'][str(x['id'])]['why'] or 'as good'}** {fig(R['each'][str(x['id'])]['quality'])}" for x in todo) + "\n\n## As one engine\n\n" + ("\n".join(f"- {' + '.join(r['names'])}: **{r['why'] or r['said']}** {fig(r.get('quality'))}" for r in R["sets"].values()) or "none") + "\n")
        json_at = name[:-3] + "-proof.json"; json.dump({"result": end, "sets": R["sets"]}, open(os.path.join(self.tree, json_at), "w", encoding="utf-8", newline="\n"), indent=1, ensure_ascii=False)
        self.commit(f"Session {s['id']} closed. {end}", *self.names(), name, json_at); self.git("switch", "-q", LINE); self.git("-c", "user.email=" + self.git("log", "-1", "--format=%ae"), "merge", "-q", "--no-ff", "-m", f"Session {s['id']}: {end}", s["branch"])
        with open(os.path.join(self.state, "sessions.jsonl"), "a", encoding="utf-8") as f: f.write(json.dumps({"id": s["id"], "goal": "review", "branch": s["branch"], "began": s["began"], "ended": time.strftime("%Y-%m-%d %H:%M"), "attempts": len(todo), "held": len(res["ids"]) if res else 0, "kept": out["names"] if took else [], "gain": out["gain"] if took else None, "us": None, "end": end, "log": end, "commit": self.git("rev-parse", "--short", "HEAD")}, ensure_ascii=False) + "\n")
        for t in ("base", "review"):
            if os.path.exists(file(t)): os.remove(file(t))
        self.keep_pool(left); os.remove(os.path.join(self.state, "session.json")); self.ses = self.goal = None; self.live.set(result=dict(out, waits=False, end=end)); log(f"session {s['id']} closed: {end}")

    # ---- the session
    def git(self, *a): return subprocess.run(["git", *a], cwd=self.tree, capture_output=True, text=True, encoding="utf-8", errors="replace", check=True).stdout.strip()

    def commits(self):
        """the model's line and its sessions, the newest first"""
        r = []
        for x in self.git("log", "--branches=" + LINE + "*", "-n", "150", "--date-order", "--shortstat", "--format=%x01%h%x02%ct%x02%s%x02%D%x02%b%x02").split("\x01")[1:]:
            h, t, subject, refs, body, stat = x.split("\x02"); n = [int(m[1]) if (m := re.search(r"(\d+) " + w, stat)) else 0 for w in ("file", "insertion", "deletion")]
            r.append({"h": h, "t": int(t), "subject": subject, "refs": [y for y in refs.split(", ") if y and "HEAD" not in y], "own": "Proposed by the served" in body or bool(re.match(r"Session \d+", subject)), "files": n[0], "add": n[1], "del": n[2]})
        return r

    def one_commit(self, h):
        """what it says and what it changed"""
        if not re.fullmatch(r"[0-9a-f]{7,40}", h): return None
        try: t, subject, body = self.git("show", "-s", "--format=%ct%x02%s%x02%b", h).split("\x02"); d = self.git("show", "-m", "--first-parent", "--format=", "-p", h)
        except (subprocess.CalledProcessError, ValueError): return None
        return {"h": h, "t": int(t), "subject": subject, "body": re.sub(r"\n*^Co-Authored-By:.*$", "", body, flags=re.M).strip(), "diff": d[:600000], "cut": len(d) > 600000}

    def commit(self, text, *files):
        self.git("add", "--", *files)
        if self.git("diff", "--cached", "--name-only"): self.git("-c", "user.email=" + self.git("log", "-1", "--format=%ae"), "commit", "-q", "-m", text); self.live.tell({"commits": True})

    def names(self):
        """the files that make up the engine's source, as the commits name them"""
        return ["engine/q4.cu"] + sorted("engine/" + os.path.basename(p) for p in glob.glob(os.path.join(self.tree, "engine", "q4_*.cuh"))) + ["engine/v2.cu"]

    @staticmethod
    def split(src):
        x = MARK.split(src)[1:]; return dict(zip(x[::2], x[1::2]))

    def source(self): return "".join(f"//@@ {os.path.basename(n)}\n" + open(os.path.join(self.tree, n), encoding="utf-8", newline="").read().replace("\r\n", "\n") for n in self.names())

    def write(self, src):
        for n, text in self.split(src).items():
            p = os.path.join(self.tree, "engine", n); was = open(p, encoding="utf-8", newline="").read(); nl = "\r\n" if "\r\n" in was else "\n"
            if was.replace("\r\n", "\n") != text: open(p, "w", encoding="utf-8", newline="").write(text.replace("\n", nl))

    def sessions(self):
        p = os.path.join(self.state, "sessions.jsonl"); return [json.loads(l) for l in open(p, encoding="utf-8")] if os.path.exists(p) else []

    def keep_ses(self):
        p = os.path.join(self.state, "session.json"); json.dump(self.ses, open(p + ".new", "w", encoding="utf-8"), ensure_ascii=False); os.replace(p + ".new", p)

    def session(self, rounds, count):
        """one session, or the rest of it"""
        if not self.ses:
            i = max([x["id"] for x in self.sessions()] + [x.get("session") or 1 for x in self.live.past()], default=0) + 1; b = f"{LINE}-s{i:02d}"
            self.git("switch", "-q", LINE); self.git("switch", "-q", "-C", b)
            src = self.source()
            self.ses = {"id": i, "goal": self.goal, "branch": b, "rounds": rounds, "done": 0, "src": src, "held": [], "answer": None, "near": [], "pairs": {m: [] for m in UNIT}, "began": time.strftime("%Y-%m-%d %H:%M")}; self.keep_ses()
            log(f"session {i}, {self.goal}, on {b}")
        s = self.ses
        if s["goal"] == "review": return self.review()
        self.server_of(s["src"]); self.live.set(session=s["id"], goal=s["goal"], rounds=s["rounds"], first=max([x["round"] for x in self.live.past()], default=0) - s["done"] + 1)
        while s["done"] < s["rounds"]: self.round(max([x["round"] for x in self.live.past()], default=0) + 1, count)
        self.close()

    def server_of(self, src):
        """the server that runs the model is built from the line it works on"""
        h, p = hashlib.sha256(src.encode()).hexdigest(), os.path.join(self.state, "server-of"); now = os.path.join(self.tree, "engine", "serve-self.exe")
        if os.path.exists(now) and os.path.exists(p) and open(p).read() == h: return
        self.live.set(phase="building the engine that runs the model"); exe, err = self.build(src, "server", "serve_q4.cu")
        if not exe: sys.exit("the server does not build: " + err)
        self.breath(); self.stop(); os.replace(exe, now); open(p, "w").write(h)

    @staticmethod
    def chosen(answer, held):
        """the parts an answer keeps, by the part's name or by that of a kernel it changed; [] for none; None if it does not say"""
        m = re.search(r"KEEP:([^\n]*)", answer)
        if not m: return None
        said = set(re.findall(r"\w+", m[1])); keep = [k for k, hs in held.items() if said & {k, *(q.split("@")[0].lstrip("=") for h in hs for q in h["new"])}]
        return keep if keep or not held or "none" in said else None

    def told_all(self, s, tried, room):
        """the session as the model is asked about it, in at most so many characters: what held in full, the rest as short as it takes"""
        top = f"The goal was to {GOALS[self.goal][2]}.\nSession {s['id']}, {s['rounds']} rounds, {len(tried)} attempts on {len({x['kernel'] for x in tried})} parts, {sum('same tokens' in x['verdict'] for x in tried)} of them with the same tokens. Every attempt:\n"
        end = "\n\nThe changes that held, and can be kept:\n" + ("\n".join(f"- {h['kernel']} (round {h['round']}, {h['gain']:+.2f} %): {h['idea'][:1200]}" for h in s["held"]) or "none")
        if self.sessions(): end += "\n\nThe last session's log:\n" + self.sessions()[-1]["log"][:3000]
        for idea, verdict, exps in ((400, 600, 300), (400, 250, 200), (300, 160, 120), (250, 160, 0), (160, 120, 0), (80, 80, 0), (0, 40, 0)):
            q = top + "\n".join(f"- {x['kernel']}: {x['idea'][:idea]} RESULT: {x['verdict'][:verdict]}" + "".join(f"\n  experiment: {e['idea'][:exps]} RESULT: {e['result'][:exps]}" for e in x.get("exps", []) if exps and e.get("result")) for x in tried) + end
            if len(q) <= room: break
        return q[:room] if len(q) <= room else q[:room - len(end)] + end

    def close(self):
        s = self.ses; tried = [x for x in self.live.past() if x.get("session") == s["id"]]; held = {}
        for h in s["held"]: held.setdefault(h["kernel"], []).append(h)
        self.ck = {"closing": True}; card = "the decision"; self.live.set(cards=[], phase=f"session {s['id']}: the model reads the results and decides", stage="adopt", active=None); self.live.card(card, f"the end of session {s['id']}")
        if not s["answer"]:
            for room in (36000, 16000):                          # the whole session has to fit beside the answer; asked once more, shorter, if no decision comes
                if self.server is None: self.serve()
                q = self.told_all(s, tried, room)
                with cf.ThreadPoolExecutor(1) as one: a = self.wait([one.submit(self.ask, card, {}, q, DECIDE, True)])[0][0]
                if self.chosen(a, held) is not None: break
                log(f"session {s['id']}: no decision in the answer ({len(a)} characters, asked with {len(q)})")
            else: a = f"KEEP: {', '.join(held) or 'none'}\nLOG:\nThe model gave no decision. All that held goes on to the last proof." + ("\n" + a if a else "")
            s["answer"] = a
            self.keep_ses()
        keep = self.chosen(s["answer"], held) or []; log(f"session {s['id']}: the model's decision: " + next((l for l in s["answer"].splitlines() if "KEEP:" in l), "none given")[:200])
        text = s["answer"].split("LOG:", 1)[-1].strip()[:4000]; src = s["src"]; gain = None; why = "nothing held" if not held else "the model kept none of what held" if not keep else None
        for k in keep:
            for h in held[k]: src = self.put(src, h["new"])
        self.live.mark(card, idea="Keeps " + ", ".join(keep) if keep else "Keeps nothing from this session")
        if keep:
            self.live.set(phase=f"session {s['id']}: what it chose is built as one engine"); f = {}
            with cf.ThreadPoolExecutor(2) as pool: f = {t: pool.submit(self.build, x, t) for t, x in (("line", s["src"]), ("chosen", src))}
            (old, e1), (new, e2) = f["line"].result(), f["chosen"].result()
            if not (old and new): why = "it does not build: " + (e1 or e2)
            else:
                self.breath(); self.stop(); self.live.set(phase=f"session {s['id']}: the chosen engine against the one in use")
                want = self.prover.checks(old)
                if None in want or self.prover.checks(new, want) != want: why = "together they change the tokens"
                else:
                    ok, gain, said = self.proves(old, new, s["pairs"], card, 1000, 60)        # pairs of its own: those that chose the changes do not count here
                    if not ok: why = f"together it is not proven that they are better: {said}"
                    else: self.live.set(phase=f"session {s['id']}: the server is built with it"); why = self.adopt(src); why is None and open(os.path.join(self.state, "server-of"), "w").write(hashlib.sha256(src.encode()).hexdigest())
            for x in (old, new):
                if x and os.path.exists(x): os.remove(x)
        taken = bool(keep) and why is None; self.write(src if taken else s["src"])
        end = f"Taken in: {', '.join(keep)}, {gain:+.2f} % {'less memory' if self.goal == 'size' else 'speed'}, the same tokens ({said})." if taken else f"Nothing taken in: {why}."
        name = f"selfwork/session-{s['id']:02d}.md"; os.makedirs(os.path.join(self.tree, "selfwork"), exist_ok=True)
        body = f"# Session {s['id']}: {self.goal}\n\n{s['began']} to {time.strftime('%Y-%m-%d %H:%M')}, {s['rounds']} rounds, {len(tried)} attempts, {len(s['held'])} held.\n{end}\n\n## The model's log\n\n{text}\n\n## Every attempt\n\n" + "\n".join(f"- {x['kernel']}: {x['idea']} **{x['verdict']}**" + "".join(f"\n  - experiment: {e['idea']} **{e['result']}**" for e in x.get("exps", []) if e.get("result")) for x in tried) + "\n"
        open(os.path.join(self.tree, name), "w", encoding="utf-8", newline="\n").write(body); files = [name]
        if s["held"]:        # the evidence: every pair behind what held, and behind what was taken in
            files.append(name[:-3] + "-proof.json"); json.dump({"held": [{q: h[q] for q in ("kernel", "round", "idea", "gain", "verdict", "proof")} for h in s["held"]], "taken in": keep if taken else [], "result": end, "pairs": s["pairs"]}, open(os.path.join(self.tree, files[1]), "w", encoding="utf-8", newline="\n"), indent=1, ensure_ascii=False)
        self.commit(f"Session {s['id']} closed. {end}", *self.names(), *files)
        self.git("switch", "-q", LINE); self.git("-c", "user.email=" + self.git("log", "-1", "--format=%ae"), "merge", "-q", "--no-ff", "-m", f"Session {s['id']}: {end}", s["branch"])
        y = [p["b"] for p in s["pairs"]["plain"]]; r = {"id": s["id"], "goal": self.goal, "branch": s["branch"], "began": s["began"], "ended": time.strftime("%Y-%m-%d %H:%M"), "attempts": len(tried), "held": len(s["held"]), "kept": keep if taken else [], "gain": gain if taken else None,
                              "us": st.mean(y) if taken and y else None, "end": end, "log": text, "commit": self.git("rev-parse", "--short", "HEAD")}
        with open(os.path.join(self.state, "sessions.jsonl"), "a", encoding="utf-8") as f: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        self.live.add(card, "kept" if taken else "verdict", end); self.live.mark(card, status="closed", verdict=end)
        for x in (os.path.join(self.state, "session.json"), self.ckpt):
            if os.path.exists(x): os.remove(x)
        self.ses = self.goal = None; log(f"session {r['id']} closed: {end}")


def leave_nothing_running():
    """this process and all it starts in one Windows job: when it ends, however it ends, they end"""
    k = ctypes.windll.kernel32; k.CreateJobObjectW.restype = k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetInformationJobObject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint]; k.AssignProcessToJobObject.argtypes = [ctypes.c_void_p] * 2
    info = (ctypes.c_uint32 * 36)(); info[4] = 0x2000; j = k.CreateJobObjectW(None, None)       # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not (k.SetInformationJobObject(j, 9, info, 144) and k.AssignProcessToJobObject(j, k.GetCurrentProcess())): log("no job object: stop the engine by hand if this program is killed")


if __name__ == "__main__":
    for x in (sys.stdout, sys.stderr): x.reconfigure(encoding="utf-8", errors="replace")      # the model writes any character
    leave_nothing_running(); w = Work(*sys.argv[1:5]); rounds, count = (int(sys.argv[5]) if len(sys.argv) > 5 else 3), (int(sys.argv[6]) if len(sys.argv) > 6 else 8)
    try:
        while True:
            w.breath(); w.session(rounds, count); w.pause(True)
    finally: w.stop(); w.lock(False)
