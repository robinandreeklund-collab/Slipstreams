"""Run with the same Python environment as check_m5_cuda_halfdocs."""
import json
from pathlib import Path
import sys
from check_m5_cuda_halfdocs import verify
from report_m5_cuda_halves import summarize


def report(budget):
    if budget not in ("full","compact"):
        raise ValueError(budget)
    ref=json.loads(Path("bench/m5_stream_cuda_prefsidefull_3.json").read_bytes())
    runs=[json.loads(Path(f"bench/m5_stream_cuda_halfdocs{budget}_{i}.json").read_bytes()) for i in range(4)]
    if len({r["log"] for r in runs})!=4:
        raise ValueError("duplicate log")
    for row,enabled in zip(runs,(True,False,False,True),strict=True):
        verify(row,ref,runs[0] if budget=="compact" else ref,runs[0]["binary"],enabled,budget=="compact")
    summarize(budget,runs,(1,0,3,2))


if __name__=="__main__":
    report(sys.argv[1])
