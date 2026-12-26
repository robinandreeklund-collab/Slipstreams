"""docs.py tools <ids.txt> <marks.json> <out dir> <positions>: the documents to train on, by length, 32 a file (h*: held subjects, g*: the rest)
docs.py chat <ids.txt> <out dir>: every logged reply. A .docs file has prompt | reply ids a line, the .in file beside it the same ids for q4 --taps."""
import sys, json, random
if sys.argv[1] == "chat":
    L = [l.rstrip("\n") for l in open(sys.argv[2]) if "|" in l]; L.sort(key=lambda l: -len(l.split()))
    for g in range(0, len(L), 32):
        b = f"{sys.argv[3]}/g{g // 32:03d}"; open(b + ".docs", "w").write("\n".join(L[g:g + 32]) + "\n"); open(b + ".in", "w").write("\n".join(",".join(l.replace("|", " ").split()) for l in L[g:g + 32]) + "\n")
    print(len(L), "documents"); sys.exit()
del sys.argv[1]
ids, marks, out, cap = sys.argv[1], json.load(open(sys.argv[2])), sys.argv[3], int(sys.argv[4]); L = open(ids).read().split("\n")[:marks["train"]]
def keep(l):
    if "|" not in l: return False
    p, r = l.split("|"); p, r = p.split(), r.split(); return "248058" in p and 9 <= len(r) and len(p) + len(r) < 4000
for pre, x, j in (("h", L[marks["before"]:marks["hmid"]], L[marks["hmid"]:marks["held"]]), ("g", L[marks["held"]:marks["gmid"]], L[marks["gmid"]:])):
    j = list(dict.fromkeys(l for l in j if keep(l))); random.Random(2).shuffle(j); n, J = 0, []          # the programmer's turns are long: at most 28 % of the positions
    for l in j:
        n += len(l.split()) - 1
        if n > (cap if pre == "g" else cap // 8) * 0.28: break
        J.append(l)
    x = list(dict.fromkeys(l for l in x if keep(l))); random.Random(2).shuffle(x); n, y = sum(len(l.split()) - 1 for l in J), list(J)
    for l in x:
        k = len(l.split()) - 1
        if n + k > (cap if pre == "g" else cap // 8): break
        n += k; y.append(l)
    print(pre, len(x), "calls", len(j), "jobs' turns; jobs kept", len(J), "kept", len(y), "positions", n, "reply tokens", sum(len(l.split("|")[1].split()) for l in y), "with a call", sum("248058" in l.split("|")[1].split() for l in y)); y.sort(key=lambda l: -len(l.split()))
    for g in range(0, len(y), 32):
        b = f"{out}/{pre}{g // 32:03d}"; open(b + ".docs", "w").write("\n".join(y[g:g + 32]) + "\n"); open(b + ".in", "w").write("\n".join(",".join(l.replace("|", " ").split()) for l in y[g:g + 32]) + "\n")
