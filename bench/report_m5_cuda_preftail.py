"""Compare the final six decodes with earlier tasks and approximate board telemetry.

The hardware samples are not CUDA events. Infer request boundaries backward
from the last sample with the cache resident. Never filter timing by clock.
"""
import json
from pathlib import Path
from statistics import median
import sys


def report(budget):
    if budget not in ("full","repeat","compact"):
        raise ValueError(budget)
    for i in range(2,6):
        path=Path(f"bench/m5_stream_cuda_prefcheck{budget}_{i}.json")
        if not path.exists():
            continue
        row=json.loads(path.read_bytes())
        tasks=row["rows"]
        if len(tasks)!=16 or any(t["generated"]!=256 for t in tasks):
            raise ValueError("unmatched tasks")
        samples=row.get("telemetry",[])
        if samples:
            if row["telemetry_fields"]!="seconds mib sm_mhz mem_mhz temp_c power_w util_pct pcie_gen pcie_width".split():
                raise ValueError("unknown fields")
            end=max(s[0] for s in samples if s[1]>=.94*row["peak_mib"])
        print(budget,i,"side",row["side"],"peak",row["peak_mib"])
        for label,group in (("last6",tasks[10:]),("first10",tasks[:10])):
            speed=sum(t["generated"]-1 for t in group)/sum(t["decode"] for t in group)
            print(label,"decode",round(speed,2),end=" ")
            if samples:
                start=end-sum(t["ttft"]+t["decode"] for t in group)
                chosen=[s for s in samples if start<=s[0]<end]
                if not chosen:
                    raise ValueError("empty window")
                print("approx medians sm,mem,temp,W,util,gen,width",
                      [round(median(x[j] for x in chosen),1) for j in range(2,9)])
                end=start
            else:
                print("unmonitored")


if __name__=="__main__":
    report(sys.argv[1])
