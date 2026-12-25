"""ABBA at 512, recheck every output against the previous 384 control."""
import json
from pathlib import Path
import sys
from check_m5_cuda_chunkcli import run

if __name__=="__main__":
    report = run(sys.argv[1],"maxchunk")
    print(report)
    with Path("bench/m5_stream_cuda_maxchunk.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
