"""Report mirrored same-binary expert file layout measurements."""
import json
from pathlib import Path
from statistics import median
import sys


def report(budget, read=False, *, split=False):
    if split and not read:
        raise ValueError("split requires read crossover")
    tag="splitread" if split else "ioread" if read else "ioorder"
    audit_tag="splitcheck" if split else "readcheck" if read else "ioaudit"
    if budget not in ("full","compact"):
        raise ValueError(budget)
    layouts=["stock","sorted","read"] if read else ["stock","single","sorted"]
    groups=[]
    # Reverse the relative order of the two experimental paths at 16 GiB.
    if read and budget=="compact":
        layouts=["stock","read","sorted"]
    for j,i in enumerate((1,4,7)):
        ref=json.loads(Path(f"bench/m5_stream_cuda_prefcold{budget}_{i}_{0 if i==7 else 1}.json").read_bytes())
        order=layouts[j:]+layouts[:j]
        for k,mode in enumerate(order+order[::-1]):
            if k%3==0:
                groups.append({})
            path=Path(f"bench/m5_stream_cuda_{tag}{budget}_{i}_{k}.json")
            r=json.loads(path.read_bytes())
            if (r["layout"]!=mode or r["budget"]!=budget or not 0<r["fill_s"]<r["cold"]-r["prefill"]
                    or not 0<max(t[1] for t in r["telemetry"])<=r["peak_mib"]<(29000 if budget=="full" else 16384)
                    or any(r[x]!=ref[x] for x in ("task","prompt","choices","misses","n","side","output_sha256"))):
                raise ValueError(path)
            groups[-1][mode]=r
    runs=[r for group in groups for r in group.values()]
    if len({r["binary"] for r in runs})!=1 or len({r["log"] for r in runs})!=18:
        raise ValueError("unmatched runs")
    for mode in layouts[1:]:
        audit=json.loads(Path(f"bench/m5_stream_cuda_{audit_tag}{budget}_{mode}.json").read_bytes())
        if (audit["verified_bytes"]!=29*512*2*(4096*768//2+4096*768//32)
                or audit["binary"]!=runs[0]["binary"] or audit["layout"]!=mode
                or audit["log"] in {r["log"] for r in runs}
                or any(audit[x]!=runs[0][x] for x in ("task","prompt","choices","misses","n","side","output_sha256"))):
            raise ValueError(f"unmatched GPU audit {mode}")
        print(mode,"GPU verified bytes",audit["verified_bytes"])
    print("peak MiB",max(r["peak_mib"] for r in runs))
    if read:
        for field in ("fill_s","cold"):
            change=[100*(g["read"][field]/g["sorted"][field]-1) for g in groups]
            print("read vs sorted",field,"median paired %",round(median(change),2),
                  "wins",sum(x<0 for x in change),"/6")
    for mode in layouts:
        if read:
            print(mode,"median process counters (page faults, read operations, read bytes)",
                  [median(g[mode][k] for g in groups) for k in ("page_faults","read_ops","read_bytes")])
        for key in ("fill_s","cold","prefill","decode"):
            v=[g[mode][key] for g in groups]
            effects=[100*(g[mode][key]/g["stock"][key]-1) for g in groups]
            print(mode,key,"median s",round(median(v),4),"median paired %",round(median(effects),2),
                  "wins",sum(x<0 for x in effects),"/6","raw",[round(x,3) for x in v])


if __name__=="__main__":
    report(sys.argv[1])
