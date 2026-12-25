"""Profile-selected group-only repair pilot, map required for each budget."""
import json
from pathlib import Path
import sys
from check_m5_cuda_w2cli import run

if __name__=="__main__":
    report=run(sys.argv[1],"w2target")
    with Path("bench/m5_stream_cuda_w2target.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
