"""Compare 32 and 16 blocks with 16 blocks issuing four vector loads."""
from pathlib import Path
import json
import sys
from check_m5_cuda_gridoc import run

if __name__=="__main__":
    report = run(sys.argv[1],vector=True)
    print(report)
    with Path("bench/m5_stream_cuda_load4.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
