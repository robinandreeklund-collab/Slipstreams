"""Is one build of the engine faster than another, and does it say the same? The answer comes with its evidence.

  python -I tools/proof.py <packed dir> <drafter dir> <A.exe> <B.exe> [chat | plain] [out.json]

A is the engine as it is, B the one with a change. Two builds that give the same tokens do the same work in their n-th
step, so they are compared step by step and a pair of runs gives one number: the median over the steps of how much
shorter B's was, in per cent. Of two runs of the very same program that number is off by 0.13 (plain steps) or 0.21
(launches with drafts), where the mean step is off by 0.6 to 0.75 and needs twenty times the runs.

Which of the two runs first is drawn at random in every pair. If B were no faster than A by more than `floor`, a pair's
number would lie above and below it symmetrically or lower, and the product over the pairs of 2 / (1 + exp(-2 (d - floor)
/ scale)) would on average never grow: it is a test martingale. So the chance that it ever reaches N is at most 1 in N,
however often one looks and whenever one stops (Ville's inequality), and nothing is assumed about how the noise is
distributed beyond the symmetry the draw gives. The scale only decides how fast evidence gathers. "Proven" means that the
product reached the N asked for. What is shown is the speed of these texts on this card and this machine.
"""
import json, math, os, random, re, statistics as st, subprocess, sys, tempfile, time

ROLE = [248045, 846, 198]                                   # the chat's opening of a user turn
TEXTS = ["248045,846,198,7734,1206,4838,264,2716,6160,13,248046,198,248045,74455,198", "785,6722,315,9625,374"]
NOISE = {"plain": 0.13, "chat": 0.21}                       # per cent, the spread of A against A (bench/results/q4-where-we-stand.txt)
draw = random.SystemRandom()


class Runner:
    """runs of one pack. go(): may this run start, and may it go on? A run that was dropped is done again"""
    def __init__(self, pack, drafter, env=None, cwd=None, wait=lambda: None, go=lambda: True):
        self.pack, self.drafter, self.cwd, self.wait, self.go = pack, drafter, cwd, wait, go
        self.env = dict(env or os.environ); b = os.path.join(os.environ["CUDA_PATH"], "bin", "x64")
        if b not in self.env["PATH"]: self.env["PATH"] = b + ";" + self.env["PATH"]

    def out(self, exe, *args, **env):
        """what a run prints, or None if it crashed or hung"""
        while True:
            self.wait(); p = subprocess.Popen([os.path.abspath(exe), self.pack, "s4", *args], cwd=self.cwd, env={**self.env, **env}, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, errors="replace"); end = time.time() + 90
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
        try: t = self.text(exe, TEXTS[which], new, metric == "chat", f.name); return t, [float(x) for x in open(f.name)]
        finally: os.remove(f.name)

    # ---- the same tokens
    def checks(self, exe, want=None):
        """what the engine says in every way it is used; with want it stops at the first difference. None where it crashed"""
        r = []
        def add(x): r.append(x); return x is not None and (want is None or want[len(r) - 1] == x)
        ok = add(self.text(exe, TEXTS[0], 200)) and add(self.text(exe, TEXTS[1], 200)) and add(self.text(exe, TEXTS[0], 600, True)) and add(self.text(exe, TEXTS[1], 300, True))
        if not ok: return r
        long = ",".join([TEXTS[0]] + ((want or r)[2]).split()[:600]) + ",248046,198," + ",".join(map(str, ROLE)) + ",7734,1206,4838,264,2716,6160,13,248046,198,248045,74455,198"      # a prompt read in wide launches, then drafted
        if not add(self.text(exe, long, 200, True)): return r
        o = self.out(exe, "--tokens", TEXTS[0], "--new", "150", "--ctx", "1024", "--streams", "8", "--vary"); m = re.search(r"^signatures:(.*)$", o or "", re.M); add(m.group(1).strip() if m else None)
        return r


def step_by_step(a, b):
    """per cent by which b's steps are shorter than a's: the median over the steps"""
    return 100 * st.median((x - y) / x for x, y in zip(a, b))


def evidence(ds, floor, scale):
    """the product that reaches N with a chance of at most 1 in N if there is no gain above the floor"""
    return math.exp(min(700, sum(math.log(2) - (math.log1p(math.exp(-2 * (d - floor) / scale)) if (d - floor) / scale > -300 else -2 * (d - floor) / scale) for d in ds)))


def prove(run, a, b, metric="chat", floor=0.05, need=100, least=3, most=24, ds=None, tell=lambda r: None):
    """pairs until it is proven that b is faster than a by more than floor per cent, or no longer worth going on. floor below zero: proven not to be slower by more than that"""
    r = {"metric": metric, "floor": floor, "need": need, "scale": NOISE[metric], "pairs": ds if ds is not None else [], "state": None}
    while True:
        d = [p["gain"] for p in r["pairs"]]; e = evidence(d, floor, r["scale"]); r.update(gain=st.mean(d) if d else 0.0, evidence=e, proven=e >= need)
        if d: tell(r)
        if e >= need: r["state"] = "proven"; return r
        if len(d) >= least and (e < 0.02 or r["gain"] + 2 * r["scale"] / math.sqrt(len(d)) < floor): r["state"] = "not faster" if floor >= 0 else "slower"; return r
        if len(d) >= most: r["state"] = "not proven"; return r
        which, first = len(d) % 2, draw.random() < 0.5; two = {}
        for x in ("a", "b") if first else ("b", "a"): two[x] = run.steps(a if x == "a" else b, metric, which)
        (ta, sa), (tb, sb) = two["a"], two["b"]
        if not ta: raise RuntimeError("the engine as it is does not run")
        if ta != tb or len(sa) != len(sb) or len(sa) < 50: r["state"] = "the tokens change" if tb else "crashed or hung"; return r
        r["pairs"].append({"gain": step_by_step(sa, sb), "a": st.median(sa), "b": st.median(sb), "text": which, "first": "a" if first else "b"})


def words(r):
    n = len(r["pairs"]); what = "with drafts" if r["metric"] == "chat" else "in the plain step"
    if r["state"] == "proven": return f"proven {what}: {r['gain']:+.2f} % over {n} pairs, " + (f"above {r['floor']:.2f} %" if r["floor"] >= 0 else f"not slower by {-r['floor']:.2f} %") + f" (a chance of at most 1 in {int(r['need']):,})"
    return f"{r['state']} {what}: {r['gain']:+.2f} % over {n} pairs (evidence {r['evidence']:.2g} of {int(r['need']):,})"


if __name__ == "__main__":
    pack, drafter, a, b = sys.argv[1:5]; metric = sys.argv[5] if len(sys.argv) > 5 else "chat"; run = Runner(pack, drafter)
    want = run.checks(a); same = None not in want and run.checks(b, want) == want; print("the same tokens in all six checks" if same else "the tokens change")
    r = prove(run, a, b, metric, tell=lambda r: print(f"  pair {len(r['pairs'])}: {r['pairs'][-1]['gain']:+.3f} %, evidence {r['evidence']:.3g}", flush=True)); print(words(r))
    if len(sys.argv) > 6: json.dump({"a": a, "b": b, "same": same, "proof": r}, open(sys.argv[6], "w"), indent=1)
