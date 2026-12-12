"""Scheduler check for engine/serve.cu: requests that start at different steps, in slots that are reused and with a
stream count that changes, must give the tokens of the same prompt run alone in engine v2. With the own weight format (V2_Q) the sums are
integers and the tokens must be identical. With the 4-bit file the products are float sums whose order depends on
the stream count, so a near-tie can fall the other way; a difference counts as an error only where the margin of
the run alone is above 0.25.

    python engine/compare_serve.py <serve exe> <v2 exe> <packed dir> <greedy json with prompt_ids> [slots]
Set V2_Q as for the engines. LONG=1: long prompts (chunked ingestion), BURST=<n>: n more requests at once.
"""
import json, os, subprocess, sys, tempfile

serve, v2, packed, ref = sys.argv[1:5]
slots = sys.argv[5] if len(sys.argv) > 5 else "16"
env = dict(os.environ); env["PATH"] = env["CUDA_PATH"] + r"\bin\x64;" + env["PATH"]
gold = json.load(open(ref, encoding="utf-8"))
prompts = [g["prompt_ids"] for g in gold]
if os.environ.get("LONG"):                                   # LONG=1: prompts of 17 to 300 tokens, so that they are ingested in chunks
    ids = [t for g in gold for t in g["prompt_ids"] + g["ref_ids"]]
    prompts = [ids[o:o + n] for o, n in ((0, 17), (20, 41), (3, 66), (50, 130), (7, 200), (11, 300))]
# (first step, max tokens, prompt): staggered starts, more requests than 8 so the stream count grows and shrinks,
# short ones so slots are reused while others run.
plan = [(0, 40, 0), (0, 12, 1), (3, 30, 2), (9, 8, 3), (9, 25, 4), (9, 60, 5), (10, 16, 0), (10, 16, 1), (10, 9, 2), (11, 33, 3),
        (12, 20, 4), (30, 20, 5), (31, 45, 1), (50, 10, 0), (70, 24, 2), (70, 24, 3), (200, 16, 4), (200, 30, 5)]
# BURST=<n>: n more requests at step 5, more than there are slots if n is large, so that some wait for a slot.
for i in range(int(os.environ.get("BURST", "0"))):
    plan.append((5, 6 + i * 7 % 40, i % len(prompts)))
d = tempfile.mkdtemp(); sp = os.path.join(d, "script.txt")
with open(sp, "w") as f:
    for step, mt, pi in plan:
        f.write(f"{step} {mt} " + " ".join(map(str, prompts[pi])) + "\n")
out = subprocess.run([os.path.abspath(serve), packed, slots, "--script", sp], capture_output=True, text=True, env=env)
got = {}
for l in out.stdout.splitlines():
    if l.startswith("REQ "):
        k, v = l[4:].split(":"); got[int(k)] = [int(x) for x in v.split()]
alone = {}
for pi in sorted({p for _, _, p in plan}):
    n = max(mt for _, mt, p in plan if p == pi)
    # The server ingests a prompt in chunks of up to 64 tokens when at least SERVE_PREFILL (default 16) of them come
    # before the last; the run alone does the same (V2_CHUNK), so the arithmetic is the same.
    e2 = dict(env); pf = int(os.environ.get("SERVE_PREFILL", "16")); chunked = pf > 0 and len(prompts[pi]) - 1 >= max(pf, 4)
    cols = "64"                                            # the server's segment length, whatever its slot count
    if chunked: e2["V2_CHUNK"] = cols; e2["V2_CHUNK_MIN"] = str(max(pf, 4))
    o = subprocess.run([os.path.abspath(v2), packed, str(n), cols if chunked else "8"] + [str(i) for i in prompts[pi]], capture_output=True, text=True, env=e2).stdout
    alone[pi] = ([int(x) for x in next(l for l in o.splitlines() if l.startswith("TOKENS 0:")).split()[2:]],
                 [float(x) for x in next(l for l in o.splitlines() if l.startswith("MARGINS 0:")).split()[2:]])
bad = ties = 0
for i, (step, mt, pi) in enumerate(plan):
    want = alone[pi][0][:mt]; g = got.get(i)
    if g != want:
        k = next((j for j, (a, b) in enumerate(zip(g or [], want)) if a != b), min(len(g or []), len(want)))
        m = alone[pi][1][k] if g and len(g) == len(want) else 99.0
        if m > 0.25 or os.environ.get("V2_Q"):
            bad += 1
            print(f"request {i} (step {step}, prompt {pi}): differs at token {k} of {mt}, margin alone {m:.4f}; got {len(g or [])} tokens")
        else: ties += 1
print(out.stderr.strip().splitlines()[-1] if out.stderr.strip() else "")
print(f"{len(plan)} requests, {bad} differ from the same prompt run alone" + (f" ({ties} more split at a near-tie, margin below 0.25)" if ties else ""))
sys.exit(1 if bad else 0)
