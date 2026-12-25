"""Combined fixed ABBA at 512, cap 256, natural English and Swedish code/document requests."""
import json
from pathlib import Path
import sys
from check_m5_cuda_autocli import run

if __name__=="__main__":
    report = run(sys.argv[1],combined=True,fixed=True)
    print(report)
    with Path("bench/m5_stream_cuda_fixdoc.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
