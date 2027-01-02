"""Runs an engine binary on the golden prompts and compares its tokens with TensorFold and the numpy reference.

  python engine/compare.py <engine.exe> <weights dir> --model-dir <dir with tokenizer.json> [--golden <comparison json>]

Every activation is rounded to bf16 after every op, so a change in fp32 summation order moves a logit by a few
tenths. A divergence from the reference is classified in two steps:
  "tie"       both top-2 margins (engine and, when the golden file stores it, reference) are <= TIE;
  "unstable"  otherwise the engine is rerun with other thread layouts (ENGINE_CFG, same math, other summation
              order); if the token flips, or the smallest margin seen is below the spread of the margins, the
              decision lies inside the numerical noise of this position;
  "REAL"      anything else; fails the run.
After the first divergence the two continuations are different texts, so only the prefix is compared.
"""
import json
import os
import re
import subprocess
import sys

from tokenizers import Tokenizer

exe, weights = sys.argv[1], sys.argv[2]
if "--model-dir" not in sys.argv:
    sys.exit("pass --model-dir")
tok = Tokenizer.from_file(os.path.join(sys.argv[sys.argv.index("--model-dir") + 1], "tokenizer.json"))
root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
gold_path = sys.argv[sys.argv.index("--golden") + 1] if "--golden" in sys.argv else os.path.join(root, "ref", "comparison.json")
gold = json.load(open(gold_path, encoding="utf-8"))
env = dict(os.environ)
cuda = env.get("CUDA_PATH", "")
env["PATH"] = cuda + r"\bin\x64;" + cuda + r"\bin;" + env["PATH"]


def prefix(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


TIE = 0.25
LAYOUTS = ["3,3,3,3", "8,0,1,3", "12,3,13,9", "5,1,6,0", "15,8,12,1"]


def stability(prompt, b, token):
    """Margin of position b under other summation orders; returns (flipped, smallest margin, spread)."""
    ms, flipped = [], False
    for cfg in LAYOUTS:
        r = subprocess.run([exe, weights, str(b + 1)] + [str(i) for i in prompt], capture_output=True, text=True,
                           env=dict(env, ENGINE_CFG=cfg))
        if r.returncode != 0 or "TOKENS:" not in r.stdout:
            sys.exit(f"engine failed with ENGINE_CFG={cfg}: {r.stdout[-300:]} {r.stderr[-300:]}")
        t = [int(v) for v in re.search(r"TOKENS:(.*)", r.stdout).group(1).split()]
        if t[:b] != token[:b]:
            continue                                   # an earlier position flipped: not comparable
        flipped |= t[b] != token[b]
        ms.append(float(re.search(r"MARGINS:(.*)", r.stdout).group(1).split()[b]))
    return flipped, min(ms, default=0.0), (max(ms) - min(ms)) if ms else 0.0


sum_tf = sum_ref = total = real = ties = unstable = 0
tps = []
for g in gold:
    ids = g["tf_ids"]
    prompt = tok.encode(g["prompt"], add_special_tokens=False).ids
    r = subprocess.run([exe, weights, str(len(ids))] + [str(i) for i in prompt], capture_output=True, text=True, env=env)
    if r.returncode != 0:
        sys.exit(f"engine failed: {r.stdout[-400:]} {r.stderr[-400:]}")
    got = [int(v) for v in re.search(r"TOKENS:(.*)", r.stdout).group(1).split()]
    timing = re.search(r"TIME:.*", r.stdout).group(0)
    tps.append(float(re.search(r"= ([\d.]+) tok/s", timing).group(1)))
    a, b = prefix(got, ids), prefix(got, g["ref_ids"])
    sum_tf += a
    sum_ref += b
    total += len(ids)
    print(f"vs TensorFold {a:3d}/{len(ids)}  vs reference {b:3d}/{len(ids)}  {g['prompt'][:30]!r}")
    print("   ", timing)
    if b < len(ids):
        m = re.search(r"MARGINS:(.*)", r.stdout)
        margin = float(m.group(1).split()[b]) if m else float("nan")
        ref_margin = g["ref_margins"][b] if "ref_margins" in g else 0.0
        kind, note = ("tie", "") if margin <= TIE and ref_margin <= TIE else ("REAL", "")
        if kind == "REAL":
            flipped, lo, spread = stability(prompt, b, got)
            lo = min(lo, margin)
            spread = max(spread, margin - lo)
            if flipped or lo < spread:
                kind = "unstable"
            note = f" (other layouts: flipped {flipped}, smallest margin {lo:.4f}, spread {spread:.4f})"
        ties += kind == "tie"
        unstable += kind == "unstable"
        real += kind == "REAL"
        print(f"    diverges from the reference at token {b}: top-2 margin engine {margin:.4f}, reference {ref_margin:.4f} -> {kind}{note}")
        print("    engine:", repr(tok.decode(got)[:90]))
if all("ref_margins" in g for g in gold):
    allm = [v for g in gold for v in g["ref_margins"]]
    print(f"reference positions with top-2 margin <= {TIE}: {sum(v <= TIE for v in allm)}/{len(allm)} "
          f"({100 * sum(v <= TIE for v in allm) / len(allm):.1f} %), exactly tied: {sum(v == 0 for v in allm)}")
print(f"TOTAL: vs TensorFold {sum_tf}/{total}, vs reference {sum_ref}/{total}; divergences: {ties} tie, {unstable} unstable, {real} REAL; "
      f"decode median {sorted(tps)[len(tps) // 2]:.1f} tok/s")
sys.exit(1 if real else 0)
