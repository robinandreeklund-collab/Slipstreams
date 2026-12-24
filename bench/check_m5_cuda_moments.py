"""Run the frozen block moment records through the same CUDA decoding control."""
import json
from pathlib import Path
import sys

from check_m5_cuda_experts import run


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("owner")
    parser.add_argument("--mode",choices=("sweep","moments"),default="moments")
    args = parser.parse_args()
    report = run(args.owner,moments=args.mode=="moments",sweep=args.mode=="sweep")
    old = json.loads(Path("bench/m5_stream_cuda_experts.json").read_bytes())
    for k in ("kernel_sha256","values","experts","device_buffer_bytes"):
        if report["decoder"][k]!=old["decoder"][k]:
            raise ValueError("decoder coverage")
    for key,case in report["cases"].items():
        baseline = old["cases"][key]
        if (case["calls"]!=baseline["calls"] or
            case["comparisons"]["original_cpu_gpu"]!=baseline["comparisons"]["original_cpu_gpu"]):
            raise ValueError("original arithmetic drift")
    print("verified calls",sum(r["calls"] for r in report["cases"].values()))
    with Path(f"bench/m5_stream_cuda_{args.mode}.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
