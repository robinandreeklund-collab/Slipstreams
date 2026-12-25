"""Validate all six orders for each prompt before reporting any comparisons."""
from itertools import permutations
from statistics import median
from check_m5_cuda_sparselong16 import PANEL,WIDTHS,schedule
from report_m5_cuda_sparsect import check,load


def report(*,mid=False):
    widths=(4,10,12) if mid else WIDTHS
    series="sparsemid" if mid else "sparselong"
    logs=set()
    results={item["length"]:{w:[] for w in widths} for item in PANEL}
    binary=load("sparsemid16_2499_4" if mid else "sparsewide16_2305_0")["binary"]
    for tag,item,k,w,ref in schedule(widths,series):
        n=item["length"]
        scalar=load(f"sparselong16_{n}_0")
        if (ref["binary"]!=binary or ref["slots"]!=1885 or
                any(ref[key]!=scalar[key] for key in ("output_sha256","choices","generated"))):
            raise ValueError("unmatched controls")
        row=load(tag)
        check(row,item,k,w,ref,logs)
        results[n][w].append(row)
    for n,arms in results.items():
        ordered=sorted((r["position"],w) for w,arm in arms.items() for r in arm)
        if [k for k,w in ordered]!=list(range(18)) or {
                tuple(w for _,w in ordered[k:k+3]) for k in range(0,18,3)}!=set(permutations(widths)):
            raise ValueError("unbalanced orders")
        direct=[100*(r["prefill_s"]/b["prefill_s"]-1) for r,b in zip(arms[widths[2]],arms[widths[1]],strict=True)]
        print(n,f"paired prefill {widths[2]} vs {widths[1]} median %",round(median(direct),2),
              "range",round(min(direct),2),round(max(direct),2),"wins",sum(x<0 for x in direct))
        for w,arm in arms.items():
            if len(arm)!=6:
                raise ValueError("incomplete order")
            print(n,w,"aggregate tok/s",round(n*len(arm)/sum(r["prefill_s"] for r in arm),2),
                  "peak MiB",max(r["peak_mib"] for r in arm),"misses",arm[0]["misses"])
            for key in ("prefill_s","cold_s","decode_s"):
                change=[100*(r[key]/b[key]-1) for r,b in zip(arm,arms[widths[0]],strict=True)]
                print(key,"median s",round(median(r[key] for r in arm),4),
                      f"paired median vs width {widths[0]} %",round(median(change),2),"wins",sum(x<0 for x in change))


if __name__=="__main__":
    import sys
    report(mid="--mid" in sys.argv[1:])
