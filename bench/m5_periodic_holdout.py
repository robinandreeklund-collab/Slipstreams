"""Verify periodic Mistral holdouts from guarded HTTP runs, in A/B/B/A order.

Each directory contains engine.log and rows.jsonl from m5_e2e.request. Use
M5_LOGIT_CHECK=1 for all runs and M5_PERIODIC_DRAFT=1 only in the B arms.
With --eight, enable periodic drafts in both arms and M5_PERIODIC_EIGHT=1
only in B. Check the histogram of verified prefixes for every request.
Call collect() from an existing guarded runner with a ready local server.
"""
import argparse
import json
from pathlib import Path
import re
import runpy

CASES = (
    ("warm", "Reply with OK.", 256),
    ("csv", "Return only raw CSV with header rack,zone,stock. Write 64 rows. "
     "Number the racks from 21 to 84. Zone cycles East, North, West, South, "
     "starting with East. Stock starts at 402 and decreases by 3 per row. No blank lines.", 2048),
    ("records", "Output only a JSON array, one object per line. Write 48 objects "
     "with fields seq, region, online and limit. seq starts at 40 and increases by 2. "
     "region cycles us, eu, jp. online is false every fifth row and true otherwise. "
     "limit is 320 except on rows 9 and 23, where it is 17. No explanation.", 3072),
    ("mixed", "Skriv en kort rapport om en cykelverkstad. Visa leveranser i en tabell "
     "med 18 rader. Anvand olika varor, priser och oregelbundna datum. "
     "Avsluta med tva meningar om restorder och kvalitet.", 2048),
    ("prose", "Explain to a gardener how a late spring frost affects apple trees. "
     "Include three unusual but practical observations. Use around 130 words. No table.", 1536),
)


def body(prompt, limit):
    return dict(messages=[dict(role="user", content=prompt)], max_tokens=limit, reasoning_effort="low")


def valid(case, text):
    if case == "csv":
        zones = ["East", "North", "West", "South"]
        expected = [f"{21+i},{zones[i%4]},{402-3*i}" for i in range(64)]
        return text.strip().splitlines() == ["rack,zone,stock"] + expected
    if case == "records":
        expected = [dict(seq=40+2*i, region=["us", "eu", "jp"][i%3],
                         online=(i+1)%5 != 0, limit=17 if i+1 in (9, 23) else 320)
                    for i in range(48)]
        try:
            actual = json.loads(text)
        except ValueError:
            return False
        return json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)
    return None


def collect(folder):
    api = runpy.run_path(str(Path(__file__).with_name("m5_e2e.py")))
    with (folder / "rows.jsonl").open("x", encoding="utf8") as out:
        for case, prompt, limit in CASES:
            history = []
            row = api["request"](body(prompt, limit), history=history)
            row.pop("frame_times")
            row.update(case=case, valid=valid(case, history[-1]["content"]))
            print(json.dumps(row), file=out, flush=True)


def read(folder, enabled, eight=False):
    import hashlib
    log = (folder / "engine.log").read_text(encoding="utf8", errors="replace")
    if ("periodic draft enabled" in log) != (enabled or eight) or (": wide rounds " in log) != (eight and enabled):
        raise ValueError(f"{folder}: unexpected periodic setting")
    data = (folder / "rows.jsonl").read_text(encoding="utf8").splitlines()
    out = {}
    for (case, prompt, limit), line in zip(CASES, data, strict=True):
        r = json.loads(line)
        u = r["usage"]
        payload = dict(body(prompt, limit), stream=True, temperature=0, seed=421,
                       stream_options={"include_usage": True})
        expected = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        if r["case"] != case or r["request_sha"] != expected or r["finish"] != "stop":
            raise ValueError(f"{folder}: invalid request or stop for {case}")
        if case in ("csv", "records") and r.get("valid") is not True:
            raise ValueError(f"{folder}: invalid {case} content")
        if not (0 < r["first_visible"] <= r["wall"] and u["decode_ms"] > 0):
            raise ValueError(f"{folder}: bad clocks for {case}")
        prefix = r"\[serve\] " + re.escape(r["id"]) + ": "
        sig = [re.findall(prefix + label + r": ([0-9a-f]{16})\b", log)
               for label in ("prefill-logits", "output-ids")]
        if any(len(x) != 1 for x in sig):
            raise ValueError(f"{folder}: missing or duplicate signatures for {case}")
        if eight and enabled:
            marks = re.findall(prefix + r"wide rounds (\d+) kept ((?:\d+ ){7}\d+)\r?$", log, re.M)
            if len(marks) != 1 or sum(map(int, marks[0][1].split())) != int(marks[0][0]):
                raise ValueError(f"{folder}: invalid wide histogram for {case}")
            r["wide_rounds"] = int(marks[0][0])
        cache = u["prompt_tokens_details"]["cached_tokens"]
        r["identity"] = (u["prompt_tokens"], u["completion_tokens"], cache, sig,
                         [r["channels"][c]["hash"] for c in ("text", "reason", "tool")])
        out[case] = r
    if eight and enabled and not any(r["wide_rounds"] for r in out.values()):
        raise ValueError(f"{folder}: no eight-position verification")
    return out


def compare(folders, eight=False):
    runs = [read(folder, flag, eight) for folder, flag in zip(folders, (False, True, True, False), strict=True)]
    result = {}
    for case, _, _ in CASES:
        rows = [run[case] for run in runs]
        if any(r["identity"] != rows[0]["identity"] for r in rows):
            raise ValueError(f"Different outputs, initial logits or cache for {case}")
        if case == "warm":
            continue
        result[case] = {}
        for arm, pair in [("A", rows[::3]), ("B", rows[1:3])]:
            wall = sum(r["wall"] for r in pair)
            tokens = sum(r["usage"]["completion_tokens"]-1 for r in pair)
            decode = sum(r["usage"]["decode_ms"] for r in pair)
            chars = sum(r["channels"]["text"]["chars"] for r in pair)
            result[case][arm] = dict(decode_tps=round(1000*tokens/decode, 2),
                                     visible_chars_s=round(1000*chars/wall, 2),
                                     first_visible_ms=round(sum(r["first_visible"] for r in pair)/2, 1),
                                     wall_ms=round(wall/2, 1))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs=4)
    parser.add_argument("--eight", action="store_true", help="compare four vs eight positions")
    args = parser.parse_args()
    print(json.dumps(compare(args.folders, args.eight), indent=2))
