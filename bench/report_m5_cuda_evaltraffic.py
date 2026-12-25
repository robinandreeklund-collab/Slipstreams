"""Summarize existing CUDA events. Charge the candidate's one-time setup."""
import json
import sys
from pathlib import Path
from statistics import median


def summarize(run):
    mtp = run["slots"] in (4031,5974,2030)
    if ((not mtp and (run["slots"] not in (2016,4032) or run["chunk"]!=128)) or len(run["cases"])!=8 or
            run["policies"]!=["LRU",f"prompt_top{run['slots']*5//6}_credit224_after_prefill" ]):
        raise ValueError("unmatched experiment")
    total = [0.,0.]
    abba = [[0.,0.],[0.,0.]]
    misses = [0,0]
    tail = [0,0]
    rank = install = 0.
    positions = 0
    cases = {}
    for key,c in run["cases"].items():
        n = c["positions"]
        setup = c["rank_install_us"]
        samples = c["us_per_token"]
        if (len(setup)!=4 or any(len(x)!=2 or min(x)<0 for x in setup)
                or len(samples)!=2 or any(len(x)!=4 or min(x)<=0 for x in samples)
                or min(c["slots_checked"])<=0 or not 1<=n<=96):
            raise ValueError("invalid observations")
        positions += n
        rank += median(x[0] for x in setup)
        install += median(x[1] for x in setup)
        times = []
        for j in (0,1):
            values = [v*n+j*sum(cost) for v,cost in zip(samples[j],setup)]
            times.append(median(values))
            total[j] += times[j]
            misses[j] += c["misses"][j]
            tail[j] += c["draft_misses" if mtp else "after16"][j]
            for k in (0,1):
                abba[k][j] += sum(values[k*2:k*2+2])/2
        cases[key] = dict(positions=n,eos=c.get("eos"),us_per_token=[x/n for x in times],
                          reduction_pct=100*(1-times[1]/times[0]))
    result = dict(slots=run["slots"],placement=run["placement"],device=run["device"],scope=run["scope"],positions=positions,misses=misses,
                after16=tail,mean_case_rank_us=rank/8,mean_case_install_us=install/8,
                weighted_us_per_token=[x/positions for x in total],
                reduction_pct=100*(1-total[1]/total[0]),
                abba_reduction_pct=[100*(1-b/a) for a,b in abba],
                wins=sum(v["reduction_pct"]>0 for v in cases.values()),cases=cases)
    if mtp:
        result["draft_misses"] = result.pop("after16")
    return result


if __name__=="__main__":
    tag = sys.argv[1] if len(sys.argv)==2 and sys.argv[1] in ("small","wide","matched","mtp","mtpbig","mtpsmall") else "eval"
    result = summarize(json.loads(Path("bench/m5_stream_cuda_"+tag+"traffic.json").read_bytes()))
    print({k:v for k,v in result.items() if k!="cases"})
    with Path("bench/m5_stream_cuda_"+tag+"report.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
