# Sampling in the server: reproducible per request, and greedy requests untouched by it.
#   python engine/compare_sample.py <serve exe> <packed dir> <reference json with prompt_ids>     (set V2_Q for the own format)
# Three scripted runs: (A) greedy and sampled requests mixed and staggered in 16 slots, (B) the same requests arriving
# in the opposite order among 20 other sampled requests in 64 slots, (C) the greedy ones alone. With the own weight
# format a sampled request must give the same tokens in A and B (same seed), and a greedy one the same in all three.
import json, sys, subprocess, os
serve, packed, ref = sys.argv[1:4]
gold = json.load(open(ref, encoding="utf-8"))
P = [g["prompt_ids"] for g in gold]
if os.environ.get("LONG"):                                   # LONG=1: prompts long enough to be ingested in chunks
    ids = [t for g in gold for t in g["prompt_ids"] + g["ref_ids"]]
    P = [ids[o:o + n] for o, n in ((0, 17), (20, 41), (3, 66), (50, 130), (7, 200), (11, 300))]
def run(lines, slots):
    f = os.path.join(os.environ["TEMP"], "mix-script.txt"); open(f, "w").write("\n".join(lines) + "\n")
    o = subprocess.run([os.path.abspath(serve), packed, str(slots), "--script", f], capture_output=True, text=True)
    return {int(l.split(":")[0][4:]): l.split(":")[1].split() for l in o.stdout.splitlines() if l.startswith("REQ")}
def ids(p): return " ".join(map(str, p))
# A: sampled and greedy requests mixed and staggered, 16 slots
A = []
for i in range(24):
    p = P[i % len(P)]
    A.append(f"{i * 3} 40 " + (f"t=0.8 p=0.95 k=50 s={100 + i} " if i % 2 else "") + ids(p))
LONG = bool(os.environ.get("LONG"))                         # the chunk width follows the slot count, so then all three runs use 64 slots
a = run(A, 64 if LONG else 16)
# B: the same requests in another order of arrival and other company, 64 slots
B = [A[i] for i in range(24)]; order = list(range(24))[::-1]
B = [f"{k} 40 " + A[i].split(" ", 2)[2] for k, i in enumerate(order)] + [f"{k} 30 t=1.3 s={k} " + ids(P[k % len(P)]) for k in range(20)]
b = run(B, 64)
# C: only the greedy ones, alone
C = [A[i] for i in range(0, 24, 2)]; c = run(C, 64 if LONG else 8)
same_s = sum(a[i] == b[order.index(i)] for i in range(1, 24, 2)); same_g = sum(a[i] == c[i // 2] and a[i] == b[order.index(i)] for i in range(0, 24, 2))
diff = sum(a[i] != a[i - 1] for i in range(1, 24, 2))
print(f"sampled requests identical across the two batches: {same_s}/12; greedy requests identical in all three runs: {same_g}/12; sampled differs from greedy on the same prompt: {diff}/12")
