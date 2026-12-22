"""Verify periodic Mistral holdouts from guarded HTTP runs, in A/B/B/A order.

Each directory contains engine.log and rows.jsonl from m5_e2e.request. Use
M5_LOGIT_CHECK=1 for all runs and M5_PERIODIC_DRAFT=1 only in the B arms.
With --eight, enable periodic drafts in both arms and M5_PERIODIC_EIGHT=1
only in B. Check the histogram of verified prefixes for every request.
With --history512, keep periodic drafts enabled in both arms and compare
M5_DECODE_BONUS=232 vs 512. In this mode --eight sets both arms to eight.
With --periodic-cache, use eight positions and history 232 in both arms,
and enable M5_PERIODIC_CACHE=1 only in B. Report switch rounds per answer.
With --combined full or --combined 16, compare ordinary adaptive decode
against periodic drafts at width eight on COMBINED_CASES. Use LRU in full,
history 232 in 16 and selective switching only in the 16 treatment arm.
With --sixteen use width eight in A and enable M5_PERIODIC_SIXTEEN=1
in B. This is a full-budget LRU test. Add --combined full to use the
new prompts instead of the original holdout.
Call collect() from an existing guarded runner with a ready local server.
Pass counter=(path_to_m5_visible_count, path_to_tok_bin) to collect() for
offline counts of visible text. --counts-from accepts the resulting JSON
for runs with identical text hashes. Rates use full client wall time.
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


COMBINED_CASES = (
    ("warm", "Reply with OK.", 256),
    ("chat", "En kund har beställt fyra blå muggar och fått två gröna. Skriv ett kort svar till kunden på "
     "svenska. Erbjud en konkret lösning och fråga om ordernummer. Max 65 ord.", 1024),
    ("records", "Output a single JSON array of 60 objects, one per line, without markdown. Fields in order: id, "
     "group, state, level. The id starts at 101 and increases by one. The group cycles red, gold, "
     "green, blue, starting with red. State is ok except for ids 112 and 149 where it is hold. Level "
     "is 7 for every object. No other text.", 4096),
    ("prose", "In 160 words or fewer, explain to a city council why shaded bus stops matter on very hot days. "
     "Include the tradeoff between shade and visibility. Use continuous prose.", 1536),
)


def body(prompt, limit):
    return dict(messages=[dict(role="user", content=prompt)], max_tokens=limit, reasoning_effort="low")


def valid(case, text, combined=False):
    if case == "csv":
        zones = ["East", "North", "West", "South"]
        expected = [f"{21+i},{zones[i%4]},{402-3*i}" for i in range(64)]
        return text.strip().splitlines() == ["rack,zone,stock"] + expected
    if case == "records":
        if combined:
            expected = [dict(id=i, group=["red", "gold", "green", "blue"][(i-101)%4],
                             state="hold" if i in (112, 149) else "ok", level=7)
                        for i in range(101, 161)]
        else:
            expected = [dict(seq=40+2*i, region=["us", "eu", "jp"][i%3],
                             online=(i+1)%5 != 0, limit=17 if i+1 in (9, 23) else 320)
                        for i in range(48)]
        try:
            actual = json.loads(text)
        except ValueError:
            return False
        return json.dumps(actual, sort_keys=True) == json.dumps(expected, sort_keys=True)
    return None


def collect(folder, counter=None, combined=False):
    import subprocess
    replies = {}
    api = runpy.run_path(str(Path(__file__).with_name("m5_e2e.py")))
    with (folder / "rows.jsonl").open("x", encoding="utf8") as out:
        for case, prompt, limit in (COMBINED_CASES if combined else CASES):
            history = []
            row = api["request"](body(prompt, limit), history=history)
            row.pop("frame_times")
            row.update(case=case, valid=valid(case, history[-1]["content"], combined))
            print(json.dumps(row), file=out, flush=True)
            if counter:
                replies[row["channels"]["text"]["hash"]] = history[-1]["content"]
    if counter:
        counts = {h: int(subprocess.check_output(counter, input=text.encode("utf8")))
                  for h, text in replies.items()}
        with (folder / "visible_counts.json").open("x", encoding="utf8") as out:
            json.dump(counts, out, sort_keys=True)


def read(folder, enabled, eight=False, history512=False, periodic_cache=False, combined=None, sixteen=False):
    import hashlib
    log = (folder / "engine.log").read_text(encoding="utf8", errors="replace")
    wide = sixteen or (enabled if combined else periodic_cache or (eight and (enabled or history512)))
    if (": sixteen rounds " in log) != (sixteen and enabled):
        raise ValueError(f"{folder}: unexpected sixteen-position setting")
    switching = enabled and (periodic_cache or combined == "16")
    periodic = wide or enabled or eight or history512 or periodic_cache
    if (": periodic-cache switch=" in log) != switching:
        raise ValueError(f"{folder}: unexpected cache switch setting")
    if ("periodic draft enabled" in log) != periodic or (": wide rounds " in log) != wide:
        raise ValueError(f"{folder}: unexpected periodic setting")
    data = (folder / "rows.jsonl").read_text(encoding="utf8").splitlines()
    out = {}
    for (case, prompt, limit), line in zip(COMBINED_CASES if combined else CASES, data, strict=True):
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
        if (combined == "full" or sixteen) and re.search(prefix + "decode-bonus ", log):
            raise ValueError(f"{folder}: unexpected decode bonus for {case}")
        if history512 or periodic_cache or combined == "16":
            bonus = "512" if history512 and enabled else "232"
            if re.findall(prefix + r"decode-bonus (\d+)\b", log) != [bonus]:
                raise ValueError(f"{folder}: wrong cache policy for {case}")
        if wide:
            marks = re.findall(prefix + r"wide rounds (\d+) kept ((?:\d+ ){7}\d+)\r?$", log, re.M)
            if len(marks) != 1 or sum(map(int, marks[0][1].split())) != int(marks[0][0]):
                raise ValueError(f"{folder}: invalid wide histogram for {case}")
            r["wide_rounds"] = int(marks[0][0])
            if sixteen and enabled:
                longer = re.findall(prefix + r"sixteen rounds (\d+) kept ((?:\d+ ){15}\d+)\r?$", log, re.M)
                if len(longer) != 1 or sum(map(int, longer[0][1].split())) != int(longer[0][0]):
                    raise ValueError(f"{folder}: invalid sixteen-position histogram for {case}")
                r["sixteen_rounds"] = int(longer[0][0])
            if switching:
                switch = re.findall(prefix + r"periodic-cache switch=(\d+)\r?$", log, re.M)
                rounds = re.findall(prefix + r"(\d+) rounds,", log)
                if len(switch) != 1 or len(rounds) != 1:
                    raise ValueError(f"{folder}: missing switch counters for {case}")
                at = int(switch[0])
                if at and (not 8 <= at <= int(rounds[0]) or int(marks[0][1].split()[-1]) < 6):
                    raise ValueError(f"{folder}: invalid switch for {case}")
                r["switch"] = at
        cache = u["prompt_tokens_details"]["cached_tokens"]
        r["identity"] = (u["prompt_tokens"], u["completion_tokens"], cache, sig,
                         [r["channels"][c]["hash"] for c in ("text", "reason", "tool")])
        out[case] = r
    if sixteen and enabled:
        if not any(r["sixteen_rounds"] for r in out.values()):
            raise ValueError(f"{folder}: no sixteen-position verification")
    elif wide and not any(r["wide_rounds"] for r in out.values()):
        raise ValueError(f"{folder}: no eight-position verification")
    return out


def compare(folders, eight=False, history512=False, counts=None, periodic_cache=False, combined=None, sixteen=False):
    if sixteen and (combined == "16" or history512 or periodic_cache or eight):
        raise ValueError("--sixteen compares eight vs sixteen with LRU at full budget")
    if combined and (combined not in ("16", "full") or eight or history512 or periodic_cache):
        raise ValueError("--combined selects both the test suite and the policy comparison")
    if periodic_cache and (history512 or eight):
        raise ValueError("--periodic-cache already specifies width and initial policy")
    runs = [read(folder, flag, eight, history512, periodic_cache, combined, sixteen)
            for folder, flag in zip(folders, (False, True, True, False), strict=True)]
    switching = periodic_cache or combined == "16"
    if switching and any(not any(r["switch"] for r in run.values()) for run in runs[1:3]):
        raise ValueError("No switch observed in a treatment run")
    result = {}
    for case, _, _ in (COMBINED_CASES if combined else CASES):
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
            if switching and arm == "B":
                result[case][arm]["switch_rounds"] = [r["switch"] for r in pair]
            if counts is not None:
                count = counts.get(rows[0]["channels"]["text"]["hash"])
                if type(count) is not int or count <= 0:
                    raise ValueError(f"No valid visible token count for {case}")
                result[case][arm].update(visible_tokens=count, visible_tps=round(1000*count*len(pair)/wall, 2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs=4)
    parser.add_argument("--eight", action="store_true", help="compare four vs eight positions")
    parser.add_argument("--history512", action="store_true", help="compare cache policies at fixed width")
    parser.add_argument("--counts-from", type=Path, help="visible_counts.json from a matching collection")
    parser.add_argument("--periodic-cache", action="store_true", help="compare static 232 vs selective 512")
    parser.add_argument("--combined", choices=("16", "full"), help="test periodic optimizations together")
    parser.add_argument("--sixteen", action="store_true", help="compare eight vs sixteen positions with LRU")
    args = parser.parse_args()
    counts = json.loads(args.counts_from.read_text("utf8")) if args.counts_from else None
    print(json.dumps(compare(args.folders, args.eight, args.history512, counts, args.periodic_cache, args.combined, args.sixteen), indent=2))
