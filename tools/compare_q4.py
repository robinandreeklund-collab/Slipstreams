"""Compare a dump of engine/q4.exe with one of tools/q4_ref.py --q (same packed weights, same tokens).

    python tools/compare_q4.py <reference dump> <engine dump> [tolerance] [-v]

Both compute the same integer products; what differs is float rounding before an input is rounded to int8, so the
residual streams agree to a few parts in a thousand at worst and usually far better. Reported per position: the
largest relative difference of a layer's residual norm, whether the chosen experts agree, the top-1 token and logit.
A position where the fed token already differs (an earlier pick fell the other way) is not compared.
"""
import json
import sys

ref, eng = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
args = [a for a in sys.argv[3:] if a != "-v"]
tol = float(args[0]) if args else 2e-2
worst = worst_logit = 0.0
bad = compared = flips = 0
first = None
for r, e in zip(ref["steps"], eng["steps"]):
    if r["token"] != e["token"]:
        print(f"pos {r['pos']}: fed token differs ({r['token']} / {e['token']}); stopping the comparison here")
        break
    compared += 1
    w, wl, ex = 0.0, None, 0
    for a, b in zip(r["layers"], e["layers"]):
        d = abs(a["norm"] - b["norm"]) / a["norm"]
        if d > w:
            w, wl = d, a["layer"]
        if set(a["experts"]) != set(b["experts"]):
            ex += 1
            if first is None:
                first = (r["pos"], a["layer"], a["experts"], b["experts"])
    flips += ex
    dl = abs(r["top"][0][1] - e["top"][0][1])
    same = r["top"][0][0] == e["top"][0][0]
    worst, worst_logit = max(worst, w), max(worst_logit, dl if same else 0.0)
    margin = r["top"][0][1] - r["top"][1][1]
    flag = "" if w <= tol and same else "   <--"
    if flag or "-v" in sys.argv:
        print(f"pos {r['pos']}: worst layer norm diff {w:.2e} (layer {wl}), layers with other experts {ex}, top-1 {r['top'][0][0]} / {e['top'][0][0]}, logit diff {dl:.2e}, reference margin {margin:.3f}{flag}")
    bad += not (w <= tol and same)
if first:
    print(f"first expert difference: pos {first[0]} layer {first[1]}: {first[2]} / {first[3]}")
print(f"{compared} positions compared, {bad} outside tolerance {tol:g}; worst layer norm difference {worst:.2e}, worst top-1 logit difference {worst_logit:.2e}, layers with other experts {flips}")
print("generated:", ref["generated"], "/", eng["generated"])
sys.exit(1 if bad else 0)
