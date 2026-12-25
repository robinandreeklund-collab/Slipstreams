"""Exact tail ABBA at 512, natural English and Swedish code/document requests."""
import json
from pathlib import Path
import sys
from check_m5_cuda_chunkcli import run

if __name__=="__main__":
    report = run(sys.argv[1],"doctail")
    print(report)
    with Path("bench/m5_stream_cuda_doctail.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
