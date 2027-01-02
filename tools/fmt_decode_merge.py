"""Merges several runs of bench/fmtdecode.exe: the smallest time per cell, derived columns recomputed.

  python tools/fmt_decode_merge.py run1.txt run2.txt ... > bench/results/fmt-decode.txt
"""
import sys

NBIG, NHOT, K = 262144, 32768, 2048
rows, order, head = {}, [], []
for path in sys.argv[1:]:
    for line in open(path, encoding="utf-8", errors="replace").read().replace("\x00", "").splitlines():
        p = line.replace("|", " ").split()
        if len(p) == 14 and p[-1] in ("ok", "MISMATCH"):
            key = (p[0], p[2])
            big, gbs, hot, nw, nt = float(p[3]), float(p[5]), float(p[6]), float(p[9]), float(p[10])
            r = rows.get(key)
            if r is None:
                order.append(key)
                rows[key] = dict(bpw=p[1], big=big, bytes=gbs * big, hot=hot, nw=nw, nt=nt, ok=p[-1])
            else:
                r["big"], r["hot"], r["nw"], r["nt"] = min(r["big"], big), min(r["hot"], hot), min(r["nw"], nw), min(r["nt"], nt)
                r["ok"] = r["ok"] if p[-1] == "ok" else p[-1]
        elif path == sys.argv[1] and line.strip() and not line.startswith("format"):
            head.append(line)
print("\n".join(head))
print(f"smallest time per cell over {len(sys.argv) - 1} runs. big: {NBIG} rows (cold), hot: {NHOT} rows (in L2); Tw/s = 1e12 weights read and decoded per second")
print("(every weight is used by all streams); sw = 1e12 stream-weights per second; nw = no weight loads, nt = no tensor products")
print(f"{'format':<11}{'b/w':>5}{'streams':>8} |{'big us':>8}{'Tw/s':>7}{'GB/s':>7} |{'hot us':>8}{'Tw/s':>7}{'sw':>7} |{'hot nw':>8}{'hot nt':>8} | check")
for key in order:
    r = rows[key]
    n = int(key[1])
    print(f"{key[0]:<11}{r['bpw']:>5}{n:>8} |{r['big']:>8.0f}{NBIG * K / r['big'] / 1e6:>7.2f}{r['bytes'] / r['big']:>7.0f} |"
          f"{r['hot']:>8.1f}{NHOT * K / r['hot'] / 1e6:>7.2f}{NHOT * K * n / r['hot'] / 1e6:>7.1f} |{r['nw']:>8.1f}{r['nt']:>8.1f} | {r['ok']}")
