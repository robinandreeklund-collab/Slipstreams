"""Reads truetok's receipts for the RTX 5090 (the deep tier, about 2 million tokens) and writes the few figures the site shows.

    python tools/site_board.py out.json              the list as it stands in truetok's repository
    python tools/site_board.py --ours receipt.json version out.json      the same figures from a receipt of our own

The formulas are those of truetok's own board (web/src/data.ts, MIT). Every receipt's seal is checked. Standard library only.
Nothing is written if anything looks wrong, so the last good list stays. .github/workflows/board.yml runs it once a day."""
import datetime, hashlib, json, os, re, sys, urllib.request

REPO = "chenwainuo/truetok"
QUALITY, SPEED = ("agentic_swe", "humanevalplus", "bfcl_v3", "reasoning", "everyday"), ("humanevalplus", "ruler", "reasoning", "everyday")


def get(url, token=None):
    h = {"User-Agent": "slipstream-board"}
    if token: h["Authorization"] = "Bearer " + token
    with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=60) as r: return json.loads(r.read(8 << 20))


def num(v, lo, hi):
    """a number within reason, or None"""
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and lo < v < hi else None


def text(v, most): return re.sub(r"[^\w .,+()/-]", "", str(v or ""))[:most].strip()


def sealed(r):
    body = {k: v for k, v in r.items() if k != "receipt_sha256"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest() == r.get("receipt_sha256")


def row(r):
    if r.get("schema") != "truetok.receipt.v1" or not sealed(r): raise ValueError("not a sealed receipt")
    t = r["tracks"]; of = lambda k: t.get(k) or {}; tele = r.get("telemetry") or {}
    q = [num(of(k).get("pass_pct"), -1, 101) for k in QUALITY if of(k).get("status") == "completed"]; s = [x for x in (num(of(k).get("median_decode_tps"), 0, 20000) for k in SPEED) if x]
    if len(q) != 5 or None in q or not s: raise ValueError("a part of the suite is missing")
    rnd = lambda v, d: None if v is None else round(v, d); watt = num(tele.get("mean_power_w"), 0, 2000)
    return {"engine": text(r["engine"].get("name"), 40), "version": text(r["engine"].get("version"), 40), "quant": text(r["model"].get("quant"), 40),
            "quality": round(sum(q) / 5, 2), "solo": round(sum(s) / len(s), 1), "c4": rnd(num(of("multithread").get("c4_agg_tps"), 0, 1e5), 1),
            "warm": rnd(num(of("ruler").get("median_warm_next_turn_ttft_ms"), 0, 1e6), 1), "cold": rnd(num(of("ruler").get("median_cold_prefill_tps"), 0, 1e6), 0),
            "vram": rnd(num(tele.get("peak_vram_mib"), 0, 1e6), 0), "watt": rnd(watt, 0), "conforming": bool((r.get("conformance") or {}).get("conforming")),
            "suite": text(r.get("protocol_version"), 12), "manifest": text(r.get("eval_manifest_sha256"), 64), "date": text(r.get("timestamp_utc"), 10)}


def main(a):
    now = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
    if a[0] == "--ours": d = {"measured": now, **row(json.load(open(a[1], encoding="utf-8"))), "version": a[2]}
    else:
        tree = get(f"https://api.github.com/repos/{REPO}/git/trees/main?recursive=1", os.environ.get("GITHUB_TOKEN")); rows, ref = [], None
        for p in sorted(x["path"] for x in tree["tree"] if re.fullmatch(r"receipts/(rtx5090_2m/[\w.-]+|ref/[\w.-]+_2m)\.json", x["path"])):
            try: x = row(get(f"https://raw.githubusercontent.com/{REPO}/main/{p}"))
            except (ValueError, KeyError, TypeError) as e: print(f"left out {p}: {e}", file=sys.stderr); continue
            if "/ref/" in p: ref = x
            else: rows.append(x)
        if len(rows) < 5: sys.exit(f"only {len(rows)} receipts could be read: the old list stays")
        rows.sort(key=lambda x: (-x["conforming"], -x["quality"], -x["solo"])); d = {"read": now, "source": "https://truetok.dev/?gpu=5090&tier=2m", "rows": rows, "reference": ref}
    with open(a[-1], "w", encoding="utf-8", newline="\n") as f: json.dump(d, f, indent=1, ensure_ascii=False); f.write("\n")
    print(json.dumps(d)[:300])


if __name__ == "__main__": main(sys.argv[1:] or sys.exit(__doc__))
