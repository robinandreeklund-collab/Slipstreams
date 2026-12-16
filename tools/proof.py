"""Is one build of the engine faster than another, and does it say the same? The answer comes with its evidence.

  python -I tools/proof.py <packed dir> <drafter dir> <A.exe> <B.exe> [chat | plain | prefill | turn] [out.json] [long ids file]

chat: launches with drafts, what a conversation runs on. plain: one token a step. prefill: a long prompt in launches of 4,096
columns. turn: the same text in launches of 256, what a kept conversation's next message is read with. The last two need a
file with the ids of a text of some 32,000 tokens.

A is the engine as it is, B the one with a change. Two builds that give the same tokens do the same work in their n-th
step, so they are compared step by step and a pair of runs gives one number: the median over the steps of how much
shorter B's was, in per cent. Of two runs of the very same program that number is mostly off by 0.02 to 0.1, but about one
pair in thirty is disturbed and off by up to 3.6, which no mean and no bell curve takes into account.

Which of the two runs first is drawn at random in every pair. If B were no faster than A by more than `floor`, a pair's
number would lie above and below it symmetrically or lower, and the product over the pairs of 1 + LOSS tanh((d - floor)
/ SCALE) would on average never grow: it is a test martingale. So the chance that it ever reaches N is at most 1 in N,
however often one looks and whenever one stops (Ville's inequality), and nothing is assumed about how the noise is
distributed beyond the symmetry the draw gives. SCALE and LOSS only decide how fast evidence gathers: a pair
can raise the product by 1.8 at most and cut it to a fifth at worst, so a disturbed pair neither proves a gain nor buries
one. "Proven" means that the product reached the N asked for. What is shown is the speed of these texts on this card and
this machine.
"""
import json, math, os, random, re, statistics as st, subprocess, sys, tempfile, time

ROLE = [248045, 846, 198]                                   # the chat's opening of a user turn
TEXTS = ["248045,846,198,7734,1206,4838,264,2716,6160,13,248046,198,248045,74455,198", "785,6722,315,9625,374"]
NOISE = {"plain": 0.25, "chat": 0.08, "prefill": 0.26, "turn": 0.11}      # per cent: nine in ten pairs of A against A are off by less (bench/results/q4-where-we-stand.txt)
SCALE, LOSS = 0.10, 0.8                                     # chosen on 136 pairs of known gain, then tried on new ones
WIDTH, LONGCTX, LEAST = {"prefill": 4096, "turn": 256}, 40960, {"prefill": 6, "turn": 50, "plain": 50, "chat": 50}      # columns a launch, the context, the fewest times a run must give
draw = random.SystemRandom()
FAIR = {"creationflags": getattr(subprocess, "NORMAL_PRIORITY_CLASS", 0)}      # an engine that is measured never runs behind other work, even when what started it does
# Quality: two engines that say different things. Both are held against the same text and the same other model, so each position
# gives a difference, and blocks of them a mean with an error. ROOM is what a changed engine may lose, with its error on top:
# nats a token of the text it foretells, and KL to the model in floating point. FALLS: so much worse that no more is asked.
ROOM, SURE, FALLS = {"nats": 0.005, "kl": 0.010}, 3.0, 0.05


class Runner:
    """runs of one pack. go(): may this run start, and may it go on? A run that was dropped is done again"""
    def __init__(self, pack, drafter, env=None, cwd=None, wait=lambda: None, go=lambda: True, long=None):
        self.pack, self.drafter, self.cwd, self.wait, self.go, self.long = pack, drafter, cwd, wait, go, long and os.path.abspath(long)
        self.env = dict(env or os.environ); b = os.path.join(os.environ["CUDA_PATH"], "bin", "x64")
        if b not in self.env["PATH"]: self.env["PATH"] = b + ";" + self.env["PATH"]

    def out(self, exe, *args, **env):
        """what a run prints, or None if it crashed or hung"""
        while True:
            self.wait(); p = subprocess.Popen([os.path.abspath(exe), self.pack, "s4", *args], cwd=self.cwd, env={**self.env, **env}, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, errors="replace", **FAIR); end = time.time() + 90
            while True:
                try: o = p.communicate(timeout=0.3)[0]; return o if p.returncode == 0 else None
                except subprocess.TimeoutExpired:
                    if self.go() and time.time() < end: continue
                    p.kill(); p.communicate(); break
            if self.go(): return None

    def text(self, exe, prompt, new, draft=False, times=None):
        a = ["--tokens", prompt, "--new", str(new), "--ctx", "2048"]; e = {}
        if draft: a += ["--drafter", self.drafter, "--draft", "8"]; e["Q4_RSLOTS"] = "9"
        if times: e["Q4_TIMES"] = times
        o = self.out(exe, *a, **e); m = re.search(r"^generated:(.*)$", o or "", re.M); return m.group(1).strip() if m else None

    def steps(self, exe, metric, which=0, new=900):
        """the tokens and every step's time in microseconds"""
        f = tempfile.NamedTemporaryFile(delete=False, suffix=".txt"); f.close()
        if metric in WIDTH:
            try: return self.read(exe, WIDTH[metric], Q4_CTIMES=f.name)[0], [float(x) for x in open(f.name)]
            finally: os.remove(f.name)
        try:
            t = self.text(exe, TEXTS[which], new, metric == "chat", f.name); return t, [float(l.split()[0]) for l in open(f.name)]
        finally: os.remove(f.name)

    def read(self, exe, cols, new=8, **env):
        """the long text read in launches of cols columns: what is said after it, and all that was printed"""
        o = self.out(exe, "--tokens", "@" + self.long, "--new", str(new), "--ctx", str(LONGCTX), "--chunk", str(cols), **env); m = re.search(r"^generated:(.*)$", o or "", re.M); return (m.group(1).strip() if m else None), o or ""

    def stages(self, exe, metric):
        """where a launch of that width spends its time, by the card's own clock: [stage, microseconds], the longest first"""
        return [[m[1], 1000 * float(m[2])] for m in re.finditer(r"^  (\S.*?)\s+([\d.]+)\s+[\d.]+ %\s*$", self.read(exe, WIDTH[metric], Q4_STAMP="1", Q4_NOFORK="1", Q4_PIPE="1")[1].partition("timeline:")[2], re.M)]

    def memory(self, exe):
        """what the engine keeps and works in beside the weights, for a context of 32K read in launches of 4,096: megabytes in all, and by line of q4.cu. None if it did not run"""
        o = self.read(exe, 4096, 1, Q4_MEM="1")[1]; m = re.search(r"^memory: ([\d.]+) MB", o, re.M)
        return (float(m[1]), [[int(x[1]), float(x[2])] for x in re.finditer(r"^memory at line (\d+): ([\d.]+) MB", o, re.M)]) if m else None

    # ---- quality, for a change that says other things
    def quiet(self, fn, *a, **kw):
        """not timed: no copy of the n-gram table"""
        was, self.env = self.env, dict(self.env, Q4_NGMAP="1")
        try: return fn(*a, **kw)
        finally: self.env = was

    def foretells(self, exe, cols=256, draft=True, picks=False):
        """the long text held against the engine: a line a position, the nats its next token took and the engine's own pick. The text is read in launches of
        cols columns and scored in those of a drafted reply, or by plain steps. None if it did not run"""
        f = tempfile.NamedTemporaryFile(delete=False, suffix=".txt"); f.close()
        try:
            o = self.quiet(self.out, exe, "--score", f.name, "--tokens", "@" + self.long, "--ctx", str(LONGCTX), "--chunk", str(cols), *(("--draft", "8") if draft else ()), **({"Q4_RSLOTS": "9"} if draft else {}), **({"Q4_SCOREPICKS": "1"} if picks else {}))
            x = [l.split() for l in open(f.name)] if o else []; return [(float(a), int(b)) for _, a, b in x] if x and all(len(l) == 3 and a_number(l[1]) for l in x) else None
        finally: os.remove(f.name)

    def distance(self, exe):
        """KL of the model in floating point to the engine, a position a number; self.ref is a folder with docs.txt and reference.npy"""
        f = tempfile.NamedTemporaryFile(delete=False, suffix=".txt"); f.close()
        try:
            o = self.quiet(self.out, exe, "--score", f.name, "--docs", os.path.join(self.ref, "docs.txt"), "--against", os.path.join(self.ref, "reference.npy"), "--ctx", "64")
            x = [l.split() for l in open(f.name)] if o else []; return [(float(a), int(b)) for a, b, _ in x] if x and all(a_number(l[0]) for l in x) else None
        finally: os.remove(f.name)

    def one_voice(self, exe, first=None):
        """does it say the same whichever way it is run? Plain steps, launches with drafts, a text read in any width. None if so, else in words where not"""
        a = first or self.foretells(exe)
        if a is None: return "it crashed"
        for what, kw in (("a text read 4,096 at a time", {"cols": 4096}), ("a text read 1,024 at a time", {"cols": 1024}), ("the head that only picks", {"picks": True}), ("plain steps", {"draft": False}), ("plain steps that only pick", {"draft": False, "picks": True})):
            b = self.foretells(exe, **kw)
            if b is None: return f"{what}: it crashed"
            n = sum(x[1] != y[1] or not kw.get("picks") and x[0] != y[0] for x, y in zip(a, b))
            if n or len(a) != len(b): return f"{what} gives other numbers than launches with drafts at {n} of {len(a)} positions"
        return None

    def written(self, exe, which=0, n=2400):
        """a given text written with drafts, whatever the engine would have said: {(position, columns): microseconds} of its launches. The fewer
        they are, the more of the drafter's guesses held. None if it did not run"""
        fs = [tempfile.NamedTemporaryFile(delete=False, suffix=".txt") for _ in range(2)]; [f.close() for f in fs]; text, times = (f.name for f in fs)
        try:
            ids = open(self.long).read().split(","); open(text, "w").write(",".join(ids[which * 9000:which * 9000 + n]))
            o = self.out(exe, "--tokens", "@" + text, "--new", str(n - 70), "--ctx", "4096", "--drafter", self.drafter, "--draft", "8", Q4_RSLOTS="9", Q4_FORCE="64", Q4_TIMES=times)
            return {(int(p), int(w)): float(us) for us, w, p in (l.split() for l in open(times))} if o else None
        finally: [os.remove(x) for x in (text, times)]

    # ---- the same tokens
    def checks(self, exe, want=None):
        """what the engine says in every way it is used; with want it stops at the first difference. None where it crashed"""
        was, self.env = self.env, dict(self.env, Q4_NGMAP="1")        # only what is said counts here: no copy of the n-gram table at the start, which the timed runs need
        try: return self.said(exe, want)
        finally: self.env = was

    def seen(self, i, got, want): pass                       # for who wants to follow the checks as they are made

    def said(self, exe, want):
        r = []
        def add(x): r.append(x); self.seen(len(r) - 1, x, want[len(r) - 1] if want else None); return x is not None and (want is None or want[len(r) - 1] == x)
        ok = add(self.text(exe, TEXTS[0], 200)) and add(self.text(exe, TEXTS[1], 200)) and add(self.text(exe, TEXTS[0], 600, True)) and add(self.text(exe, TEXTS[1], 300, True))
        if not ok: return r
        long = ",".join([TEXTS[0]] + ((want or r)[2]).split()[:600]) + ",248046,198," + ",".join(map(str, ROLE)) + ",7734,1206,4838,264,2716,6160,13,248046,198,248045,74455,198"      # a prompt read in wide launches, then drafted
        if not add(self.text(exe, long, 200, True)): return r
        o = self.out(exe, "--tokens", TEXTS[0], "--new", "150", "--ctx", "1024", "--streams", "8", "--vary"); m = re.search(r"^signatures:(.*)$", o or "", re.M)
        if not add(m.group(1).strip() if m else None) or not self.long: return r
        for cols in (4096, 256, 1024):                       # a long prompt, at the widths that go through different kernels
            if not add(self.read(exe, cols, 64)[0]): break
        return r


def a_number(x): return x.replace(".", "", 1).replace("-", "", 1).isdigit()


def worse(a, b, block=64):
    """how much more b lost than a at the same positions: the mean, and its error from the means of blocks (a document or a stretch of text each)"""
    d = [y[0] - x[0] for x, y in zip(a, b)]; m = [st.mean(d[i:i + block]) for i in range(0, len(d) - block + 1, block)]; return st.mean(d), st.stdev(m) / math.sqrt(len(m))


def step_by_step(a, b):
    """per cent by which b's steps are shorter than a's: the median over the steps"""
    return 100 * st.median((x - y) / x for x, y in zip(a, b))


def evidence(ds, floor):
    """the product that reaches N with a chance of at most 1 in N if there is no gain above the floor"""
    return math.exp(min(700, sum(math.log1p(LOSS * math.tanh((d - floor) / SCALE)) for d in ds)))


def prove(run, a, b, metric="chat", floor=0.05, need=100, least=6, most=24, ds=None, tell=lambda r: None, other=False):
    """pairs until it is proven that b is faster than a by more than floor per cent, or no longer worth going on. floor below zero: proven not to be slower by more than that.
    other: b says other things, so its steps are compared by their number, and for the launches with drafts both write the same given text"""
    r = {"metric": metric, "floor": floor, "need": need, "pairs": ds if ds is not None else [], "state": None}
    while True:
        d = [p["gain"] for p in r["pairs"]]; e = evidence(d, floor); r.update(gain=st.median(d) if d else 0.0, evidence=e, proven=e >= need)
        if d: tell(r)
        if e >= need: r["state"] = "proven"; return r
        if len(d) >= least and (e < 0.02 or r["gain"] + 2 * SCALE / math.sqrt(len(d)) < floor): r["state"] = "not faster" if floor >= 0 else "slower"; return r
        if len(d) >= most: r["state"] = "not proven"; return r
        which, first = len(d) % 2, draw.random() < 0.5; two = {}
        given = other and metric == "chat"
        for x in ("a", "b") if first else ("b", "a"): two[x] = (run.written if given else lambda *q: run.steps(q[0], metric, q[1]))(a if x == "a" else b, which)
        if given:                                            # the same text written by both: the launches that stand at the same place and are as wide
            A, B = two["a"], two["b"]
            if not A: raise RuntimeError("the engine as it is does not run")
            ks = sorted(set(A) & set(B or ()))
            if len(ks) < len(A) / 2: r["state"] = "the drafts are others" if B else "crashed or hung"; return r
            sa, sb = [A[k] for k in ks], [B[k] for k in ks]; r["pairs"].append({"gain": step_by_step(sa, sb), "a": st.median(sa), "b": st.median(sb), "text": which, "first": "a" if first else "b"}); continue
        (ta, sa), (tb, sb) = two["a"], two["b"]
        if not ta: raise RuntimeError("the engine as it is does not run")
        if other and tb and min(len(sa), len(sb)) >= LEAST[metric]: r["pairs"].append({"gain": step_by_step(sa, sb), "a": st.median(sa), "b": st.median(sb), "text": which, "first": "a" if first else "b"}); continue
        if ta != tb or len(sa) != len(sb) or len(sa) < LEAST[metric]: r["state"] = "the tokens change" if tb else "crashed or hung"; return r
        r["pairs"].append({"gain": step_by_step(sa, sb), "a": st.median(sa), "b": st.median(sb), "text": which, "first": "a" if first else "b"})


def words(r):
    n = len(r["pairs"]); what = {"chat": "with drafts", "plain": "in the plain step", "prefill": "reading a long prompt", "turn": "reading a next turn"}[r["metric"]]
    if r["state"] == "proven": return f"proven {what}: {r['gain']:+.2f} % over {n} pairs, " + (f"above {r['floor']:.2f} %" if r["floor"] >= 0 else f"not slower by {-r['floor']:.2f} %") + f" (a chance of at most 1 in {int(r['need']):,})"
    return f"{r['state']} {what}: {r['gain']:+.2f} % over {n} pairs (evidence {r['evidence']:.2g} of {int(r['need']):,})"


if __name__ == "__main__":
    pack, drafter, a, b = sys.argv[1:5]; metric = sys.argv[5] if len(sys.argv) > 5 else "chat"; run = Runner(pack, drafter, long=sys.argv[7] if len(sys.argv) > 7 else None)
    want = run.checks(a); same = None not in want and run.checks(b, want) == want; print(f"the same tokens in all {len(want)} checks" if same else "the tokens change")
    r = prove(run, a, b, metric, tell=lambda r: print(f"  pair {len(r['pairs'])}: {r['pairs'][-1]['gain']:+.3f} %, evidence {r['evidence']:.3g}", flush=True)); print(words(r))
    if len(sys.argv) > 6: json.dump({"a": a, "b": b, "same": same, "proof": r}, open(sys.argv[6], "w"), indent=1)
