"""Checks a v2 engine binary against the reference tokens: every golden prompt in all streams.

  python engine/compare_v2.py <v2 exe> <packed dir> <comparison json> [streams] [model dir]
"""
import json, os, re, subprocess, sys
exe, weights, gold = sys.argv[1], sys.argv[2], json.load(open(sys.argv[3], encoding="utf-8"))
B = int(sys.argv[4]) if len(sys.argv) > 4 else 16
env = dict(os.environ); env["V2_SHOW"] = str(B)
total = same = 0; bad = 0
for g in gold:
    ids = g.get("prompt_ids")
    if ids is None:                                    # older comparison files: tokenize with the model's tokenizer
        if len(sys.argv) < 6: sys.exit("comparison file has no prompt_ids: pass the model dir as the fifth argument")
        from tokenizers import Tokenizer
        ids = Tokenizer.from_file(os.path.join(sys.argv[5], "tokenizer.json")).encode(g["prompt"], add_special_tokens=False).ids
    want = g["ref_ids"]
    r = subprocess.run([exe, weights, str(len(want)), str(B)] + [str(i) for i in ids], capture_output=True, text=True, env=env)
    rows = re.findall(r"^TOKENS (\d+):(.*)$", r.stdout, re.M)
    if not rows: sys.exit("engine failed: " + r.stdout[-300:] + r.stderr[-300:])
    worst = len(want); where = None
    for b, line in rows:
        t = [int(v) for v in line.split()]
        n = 0
        while n < min(len(t), len(want)) and t[n] == want[n]: n += 1
        if n < worst: worst, where = n, int(b)
    total += len(want); same += worst
    note = ""
    if worst < len(want):
        m = g["ref_margins"][worst]; note = f"  stream {where} differs at {worst}, reference margin {m}"; bad += m > 0.25
    print(f"{worst:3d}/{len(want):3d} in all {len(rows)} streams  {g['prompt'][:34]!r}{note}")
print(f"TOTAL {same}/{total}; divergences with reference margin above 0.25: {bad}")
sys.exit(1 if bad else 0)
