"""Summarize existing CUDA CLI logs only. Components are rounded wall ms."""
import json
from pathlib import Path
import re
import sys

FIELDS = ["drafter steps","screened head","window batch","window head",
          "host pick","drafter rows","rest","all"]
REGEX = ", ".join(re.escape(k)+r" (-?\d+\.\d+)" for k in FIELDS)


def read(path):
    return json.loads(path.read_bytes())


def parse(row):
    log = (Path(".stream-lab/mtptraces")/row["log"]).read_text(errors="replace")
    matches = re.findall(r"m5: spec, ms a round, all \(positions (\d+) to \d+, [^\n]+?\): "+REGEX,log)
    stat = re.findall(r"m5: spec: (\d+) rounds, (\d+) words .*?windows of 1, 2, 4: (\d+), (\d+), (\d+);",log)
    transfers = re.findall(r"experts, by the card: (\d+) chosen, (\d+) brought",log)
    if len(matches)!=1 or len(stat)!=1 or transfers!=[(str(row["choices"]),str(row["misses"]))]:
        raise ValueError(row["log"])
    rounds,words,*windows = map(int,stat[0])
    parts = list(map(float,matches[0][1:]))
    if (rounds!=sum(windows) or words<row["generated"]-1 or int(matches[0][0])!=row["prompt"]
            or abs(sum(parts[:-1])-parts[-1])>.041 or parts[-1]<=0):
        raise ValueError((row["log"],stat,matches))
    return rounds,words,windows,parts


def report(mode):
    base = Path("bench")
    prefix = "m5_stream_cuda_"+mode
    summary = read(base/(prefix+".json"))
    result = {}
    for arm in ("fixedbase","fixedcredit"):
        samples = []
        for key in summary["paired_decode_gain_pct"]:
            for trial in range(4):
                r = read(base/f"{prefix}_{key}_{trial}.json")
                if r["trial"]!=trial or r["task"]!=key:
                    raise ValueError("unmatched metadata")
                if arm==r["arm"]:
                    samples.append(parse(r))
        if len(samples)!=16:
            raise ValueError("incomplete")
        rounds = sum(s[0] for s in samples)
        ms = {k:round(sum(s[0]*s[3][i] for s in samples),3) for i,k in enumerate(FIELDS)}
        result[arm] = dict(rounds=rounds,words=sum(s[1] for s in samples),
                           windows=list(map(sum,zip(*(s[2] for s in samples)))),
                           window_batch_pct=100*ms["window batch"]/ms["all"],total_ms=ms)
    return result


if __name__=="__main__":
    for mode in sys.argv[1:]:
        if mode not in ("fit16","fixed16","fixedtime","adaptive16"):
            raise ValueError(mode)
        out = report(mode)
        print(mode,out)
        with Path(f"bench/m5_stream_cuda_profile_{mode}.json").open("x") as f:
            json.dump(out,f,indent=2,allow_nan=False)
            f.write("\n")
