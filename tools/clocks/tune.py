"""Finds the highest clock offsets at which every reply stays the same as at the card's own clocks.

    python tools/clocks/tune.py <server.exe> <packed dir> <tag> [slots]          search, then back to 0
    python tools/clocks/tune.py ... --hold CORE MEM                              keep one setting until Ctrl-C
    python tools/clocks/tune.py ... --base                                       only measure as the card stands

The server reads its settings from the environment as usual (ENGINE_DRAFTER, ENGINE_CTX). helper.py must run as
administrator beside it, except with --base. A step runs 25 prompts one at a time, twice, the same 25 with eight at once,
and three cold prompts of about 32K tokens; greedy replies are the same at every clock, so one that differs is a fault of the
card. The core goes up first, then memory, and the choice stays below the highest step that passed.
"""
import argparse, json, os, socket, statistics as st, subprocess, sys, threading, time

import helper

PORT = 8298
CORE_STEPS, CORE_BACK = (75, 125, 175, 200, 225, 250, 275, 300), 50
MEM_STEPS, MEM_BACK = (500, 1000, 1500, 2000, 2500, 3000), 500
PROMPTS = {
    "code": ["Write a Python class for an LRU cache with get, put and a size limit, with docstrings and three tests.", "Write quicksort in Rust with comments.",
             "Write a C function that parses an IPv4 address and returns an error code, with a main that tests it.", "Write a Python function that returns the longest palindromic substring of s. Only code.",
             "Write a JavaScript debounce function and explain each line.", "Write SQL that finds the three best paid employees in each department, and explain it."],
    "math": ["A train leaves at 9:10 at 80 km/h, another at 9:40 at 110 km/h on the same track. When does the second catch up?", "Find all real solutions of x^4 - 5x^2 + 4 = 0 and show the steps.",
             "How many ways can 8 people sit around a round table if two of them must not sit together?", "Compute the integral of x^2 e^x from 0 to 1 step by step.",
             "What is the remainder when 7^100 is divided by 13?", "A box holds 5 red and 7 blue balls. Three are drawn. What is the chance of exactly two red?"],
    "prose": ["Explain how a bicycle stays upright.", "What caused the fall of Rome?", "Write a short story about a lighthouse keeper who finds a letter.", "What are the pros and cons of working from home?",
              "Plan a three day trip to Lisbon.", "Explain inflation to a ten year old.", "Write a formal letter asking a landlord to repair the heating.", "Compare tea and coffee in health, culture and cost."],
    "swedish": ["Förklara hur en värmepump fungerar.", "Skriv en kort berättelse om en fyrvaktare.", "Vilka är de viktigaste händelserna i Sveriges historia?", "Ge mig ett recept på kanelbullar.", "Hur fungerar den svenska riksdagen?"],
}
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
say = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)


def ask(text, limit):
    """One streamed reply: text, its tokens a second after the first, prompt tokens a second before it, its tokens."""
    body = json.dumps({"model": "x", "messages": [{"role": "user", "content": text}], "max_tokens": limit, "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}).encode()
    s = socket.create_connection(("127.0.0.1", PORT), 60); s.settimeout(60); t0 = time.perf_counter(); got = []; first = None
    s.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
    while d := s.recv(1 << 16):
        got.append(d)
        if first is None and b'content":"' in d: first = time.perf_counter()
        if b"[DONE]" in d: break
    end = time.perf_counter(); s.close(); reply = ""; new = prompt = 0
    if first is None: raise RuntimeError("no reply")
    for line in b"".join(got).split(b"\n"):
        i = line.find(b"data: {")
        if i < 0: continue
        j = json.loads(line[i + 6:]); u = j.get("usage") or {}; new = u.get("completion_tokens", new); prompt = u.get("prompt_tokens", prompt)
        for c in j.get("choices") or []: reply += (c["delta"].get("reasoning_content") or "") + (c["delta"].get("content") or "")
    return reply, (new - 1) / max(end - first, 1e-9), prompt / (first - t0), new


class Bench:
    def __init__(self, a): self.a = a; self.ref = None

    def sample(self, stop, out):
        while not stop.wait(1):
            r = subprocess.run(["nvidia-smi", "-i", "0", "--query-gpu=clocks.sm,clocks.mem,power.draw,temperature.gpu", "--format=csv,noheader,nounits"], capture_output=True, text=True)
            try: out.append([float(x) for x in r.stdout.split(",")])
            except ValueError: pass

    def run(self):
        env = dict(os.environ); env.setdefault("ENGINE_CTX", "8192"); env.setdefault("ENGINE_LONG", "131072"); d = {}; seen = []; stop = threading.Event(); watch = None
        log = open(os.path.join(helper.STATE, "server.log"), "w"); p = subprocess.Popen([os.path.abspath(self.a.server), self.a.packed, self.a.tag, str(self.a.slots), str(PORT)], env=env, stdout=log, stderr=log)
        try:
            for _ in range(120):
                if p.poll() is not None: raise RuntimeError("the server stopped while loading")
                try: socket.create_connection(("127.0.0.1", PORT), 1).close(); break
                except OSError: time.sleep(1)
            ask("Hello", 30); watch = threading.Thread(target=self.sample, args=(stop, seen)); watch.start()
            flat = [(k, q) for k, qs in PROMPTS.items() for q in qs]; rate = {k: [] for k in PROMPTS}; one = []; wrong = 0
            for turn in range(2):
                for i, (k, q) in enumerate(flat):
                    r = ask(q, 700); rate[k].append(r[1])
                    if turn == 0: one.append(r[0])
                    else: wrong += r[0] != one[i]
            d["kinds"] = {k: st.mean(v) for k, v in rate.items()}; d["one"] = st.mean(d["kinds"].values())
            many, bad, todo, lock = [None] * len(flat), [], iter(range(len(flat))), threading.Lock()

            def work():
                while True:
                    with lock: i = next(todo, None)
                    if i is None: return
                    try: many[i] = ask(flat[i][1], 700)
                    except Exception as x: bad.append(repr(x)); return
            t0 = time.perf_counter(); ts = [threading.Thread(target=work) for _ in range(8)]; [t.start() for t in ts]; [t.join() for t in ts]
            if bad: raise RuntimeError(bad[0])
            d["eight"] = sum(r[3] for r in many) / (time.perf_counter() - t0)
            text = open(os.path.join(ROOT, "ANALYSIS-AND-MVP-PLAN.md"), encoding="utf-8").read()[:130000]
            cold = [ask(f"Part {i}.\n{text}\n\nSay in three sentences what this is about.", 120) for i in range(3)]; d["cold"] = st.median(r[2] for r in cold)
            every = one + [r[0] for r in cold]; self.ref = self.ref or every
            d["wrong"] = wrong + sum(x != y for x, y in zip(every, self.ref)) + sum(r[0] != x for r, x in zip(many, self.ref)); d["of"] = len(every) + 2 * len(one)
        except Exception as x: d["error"] = repr(x)
        finally:
            stop.set(); p.poll() is None and p.terminate(); p.wait(); watch and watch.join(); log.close()
        load = [x for x in seen if x[2] > 300] or seen
        if load: d["sm"], d["dram"], d["watt"] = [st.median(x[i] for x in load) for i in range(3)]; d["hot"] = max(x[3] for x in load)
        d["ok"] = "error" not in d and d["wrong"] == 0; return d


class Clocks:
    """Asks the helper for a setting and keeps asking: when this program ends, however it ends, the helper goes back to 0."""
    def __init__(self): self.want = (0, 0); self.end = threading.Event(); self.t = threading.Thread(target=self.beat, daemon=True); self.t.start()

    def beat(self):
        while not self.end.is_set(): helper.swap("want.json", dict(core=self.want[0], mem=self.want[1], t=time.time())); self.end.wait(3)

    def there(self):
        g = helper.read("got.json"); return g if g and time.time() - g["t"] < 15 else None

    def holds(self):
        g = self.there(); return bool(g) and (g["core"], g["mem"]) == self.want and not g["errors"]

    def set(self, core, mem):
        self.want = (core, mem); t0 = time.time()
        while not self.holds():
            g = self.there()
            if g and g["errors"]: raise SystemExit("the card did not take the setting: " + "; ".join(g["errors"]))
            if time.time() - t0 > 60: raise SystemExit("helper.py does not answer")
            time.sleep(1)

    def close(self): self.want = (0, 0); time.sleep(8); self.end.set(); self.t.join()


def show(name, d, base):
    if "error" in d: return say(name, "FAILED:", d["error"])
    p = lambda k: f"{d[k]:,.0f} ({100 * (d[k] / base[k] - 1):+.1f} %)"
    say(f"{name}: one stream {p('one')}, eight {p('eight')}, cold {p('cold')} tok/s | {d.get('sm', 0):.0f}/{d.get('dram', 0):.0f} MHz, {d.get('watt', 0):.0f} W, {d.get('hot', 0):.0f} C | replies that differ: {d['wrong']} of {d['of']}")


def search(bench, clocks):
    def step(core, mem):
        clocks.set(core, mem); time.sleep(2); d = bench.run()
        if not clocks.holds(): raise SystemExit("the setting was lost during a measurement")
        with open(os.path.join(helper.STATE, "steps.jsonl"), "a") as f: f.write(json.dumps(dict(d, core=core, mem=mem)) + "\n")
        show(f"core {core:+d}, memory {mem:+d}", d, step.base or d); return d
    step.base = None; base = step.base = step(0, 0)
    if not base["ok"]: raise SystemExit("the replies differ at the card's own clocks: nothing to tune")

    def climb(steps, at, back):
        good, best = [0], 0
        for v in steps:
            d = step(*at(v))
            if not d["ok"]: clocks.want = (0, 0); time.sleep(20); break
            worth = d["one"] / base["one"] + .2 * d["cold"] / base["cold"]
            if worth < best * .985: say("slower than before, stopping here"); break
            best = max(best, worth); good.append(v)
        return max([g for g in good if g <= good[-1] - back] or [0])
    core = climb(CORE_STEPS, lambda v: (v, 0), CORE_BACK); mem = climb(MEM_STEPS, lambda v: (core, v), MEM_BACK); good = 0
    while good < 3 and (core or mem):
        if step(core, mem)["ok"]: good += 1
        else: good = 0; core, mem = max(0, core - CORE_BACK), max(0, mem - MEM_BACK)
    step(0, 0); say(f"Chosen: core {core:+d}, memory {mem:+d}. A few minutes at a setting do not prove it: run your own long job at it too.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument("server"); p.add_argument("packed"); p.add_argument("tag"); p.add_argument("slots", nargs="?", type=int, default=8)
    p.add_argument("--hold", nargs=2, type=int, metavar=("CORE", "MEM")); p.add_argument("--base", action="store_true"); a = p.parse_args(); os.makedirs(helper.STATE, exist_ok=True); bench = Bench(a)
    if a.base: d = bench.run(); show("as the card stands", d, d); return 0 if d["ok"] else 1
    clocks = Clocks()
    try:
        if not clocks.there(): say("waiting for helper.py, started as administrator")
        while not clocks.there(): time.sleep(1)
        if a.hold:
            clocks.set(*a.hold); say("core %+d, memory %+d; Ctrl-C puts the card back" % tuple(a.hold))
            while True:
                time.sleep(5)
                if not clocks.holds(): raise SystemExit("the setting was lost")
        search(bench, clocks)
    except KeyboardInterrupt: pass
    finally: clocks.close(); say("back to the card's own clocks")


if __name__ == "__main__": sys.exit(main())
