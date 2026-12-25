"""Report only, no inference or timing on host. Analyze recorded CUDA events."""
import json
from pathlib import Path
from statistics import median


def load(tag):
    return json.loads(Path("bench/m5_stream_cuda_"+tag+".json").read_bytes())


def report():
    measured = load("placetime")
    expected = load("answercache")
    if (measured["device"]!=expected["device"] or measured["slots"]!=expected["slots"]
            or measured["policies"]!=expected["policies"] or measured["chunk"]!=128
            or set(measured["cases"])!=set(expected["decode_lengths"])):
        raise ValueError("unmatched runs")
    data = {}
    total = [0.,0.]
    misses = [0,0]
    pairs = [0.]*4
    for key,count in expected["decode_lengths"].items():
        case = measured["cases"][key]
        a,b = case["us_per_token"]
        if (case["positions"]!=count or len(a)!=8 or len(b)!=8 or min(a+b)<=0
                or len(case["misses"])!=2 or min(case["misses"])<0):
            raise ValueError("incomplete CUDA event samples")
        times = [median(a),median(b)]
        for i in range(2):
            total[i] += times[i]*count
            misses[i] += case["misses"][i]
        # Each pair of consecutive samples per arm is one ABBA cycle.
        for j in range(4):
            pairs[j] += count*(sum(b[2*j:2*j+2])-sum(a[2*j:2*j+2]))/2
        data[key] = dict(median_us_per_token=times,saved_misses=case["misses"][0]-case["misses"][1])
    n = sum(expected["decode_lengths"].values())
    if n!=expected["positions"]:
        raise ValueError("unmatched position counts")
    saved = misses[0]-misses[1]
    return dict(device=measured["device"],positions=n,chunk=128,slots=measured["slots"],
                policies=measured["policies"],misses=misses,weighted_case_median_us_per_token=[x/n for x in total],
                abba_delta_us_per_token=[x/n for x in pairs],
                min_unhidden_us_per_saved_miss=max(0.,total[1]-total[0])/saved if saved>0 else None,
                scope="Placement only. No DMA, expert math, logits, draft or serving.",cases=data)


if __name__=="__main__":
    result = report()
    print({k:v for k,v in result.items() if k!="cases"})
    with Path("bench/m5_stream_cuda_placereport.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
