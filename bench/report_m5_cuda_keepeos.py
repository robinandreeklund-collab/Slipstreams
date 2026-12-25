"""Check 11 scored retention outputs against the unmodified reader at equal capacity."""
import sys
from report_m5_cuda_promptkeep import load


def report(budget):
    if budget not in ("compact","full"):
        raise ValueError(budget)
    slots,limit,tag=(2262,16384,"cacheeoscompact") if budget=="compact" else (5974,29000,"readeosfull")
    candidate=load("promptkeep")["binary"]
    stock=load("fileread")["binary"]
    logs=set()
    total=peak=0
    misses=[0,0]
    for ref in load("func16_funcbase")["rows"]:
        key=ref["task"]
        a=load(f"{tag}_{key}")
        b=load(f"keepeos{budget}_{key}")
        if (a["binary"]!=stock or b["binary"]!=candidate or not b["correct"] or not b["eos"]
                or not 0<b["peak_mib"]<limit or a["slots"]!=slots or b["slots"]!=slots
                or a["input_sha256"]!=b["input_sha256"] or a["prompt"]!=b["prompt"]
                or any(a[k]!=b[k] or b[k]!=ref[k] for k in ("task","generated","choices","output_sha256"))):
            raise ValueError(f"unmatched answer {key}")
        logs.update((a["log"],b["log"]))
        total+=b["generated"]
        peak=max(peak,b["peak_mib"])
        misses[0]+=a["misses"]
        misses[1]+=b["misses"]
    if len(logs)!=22:
        raise ValueError("incomplete or repeated launch")
    print(budget,"matched EOS",11,"tokens",total,"peak",peak,"misses",misses)


if __name__=="__main__":
    report(sys.argv[1])
