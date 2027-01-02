"""Counts the instructions of the main loop (the smallest backward-branch loop holding all tensor-core instructions)
of every kernel in a `cuobjdump -sass` listing of bench/fmtdecode.exe, and relates them to the weights of one pass.

  cuobjdump -sass bench/fmtdecode.exe > sass.txt ; python tools/fmt_sass_count.py sass.txt
"""
import collections
import re
import sys

txt = open(sys.argv[1], encoding="utf-8", errors="replace").read()
NAMES = {"grp": ["nib", "r4", "r3", "r2", "nib-i4", "r4-i4", "r3-i4", "r2-i4"], "tall": ["nib", "r4", "r3", "r2", "nib-i4", "r4-i4", "r3-i4", "r2-i4"]}
rows = []
for f in re.split(r"\n\s*Function : ", txt)[1:]:
    name = f.split("\n", 1)[0].strip()
    m = re.match(r"_Z\d+k_(grp|tall|fitq)I((?:Li\d+E)+)E", name)
    if not m:
        continue
    kind, args = m.group(1), [int(v) for v in re.findall(r"Li(\d+)E", m.group(2))]
    if args[-1] != 0:                                   # X = 0: the real kernel
        continue
    ins = [(int(a, 16), op, rest) for a, op, rest in re.findall(r"/\*([0-9a-f]{4,})\*/\s+(?:@!?U?P\d+\s+)?([A-Z][A-Z0-9_.]*)([^;]*);", f)]
    nmma = sum("MMA" in op for _, op, _ in ins)
    best = None
    for a, op, rest in ins:
        t = re.search(r"0x([0-9a-f]+)", rest) if op.startswith("BRA") else None
        if t and int(t.group(1), 16) < a:
            body = [i for i in ins if int(t.group(1), 16) <= i[0] <= a]
            if sum("MMA" in i[1] for i in body) == nmma and (best is None or len(body) < len(best)):
                best = body
    if not best:
        continue
    if kind == "fitq":
        label = {0: "t2/128" if args[1] == 8 else "t3/128", 1: "r4-i8/128", 2: "nib-i8/128"}[args[0]]
        no, weights = args[3], 8192
    else:
        label = NAMES[kind][args[0]] + ("/16" if kind == "grp" else "/128")
        no, weights = args[1], 1024 if kind == "grp" else 8192
    c = collections.Counter(op.split(".")[0] for _, op, _ in best)
    rows.append((label, 8 * no, len(best), nmma, len(best) * 32 / weights, ", ".join(f"{k} {v}" for k, v in c.most_common(7))))
print("main loop of every kernel (one pass over one group of 64 columns for the warp's rows), from the SASS listing")
print(f"{'format':<12}{'streams':>8}{'instr':>7}{'mma':>5}{'instr/weight':>14}  most frequent")
for r in sorted(rows, key=lambda r: (r[1], r[0])):
    print(f"{r[0]:<12}{r[1]:>8}{r[2]:>7}{r[3]:>5}{r[4]:>14.2f}  {r[5]}")
