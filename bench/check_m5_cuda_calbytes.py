"""Matched warm-up expert payload for the fixed one-draft CLI."""
import sys
from check_m5_cuda_payloadfull import run

if __name__=="__main__":
    for arm in (0,1):
        run(sys.argv[1],skip_cal=arm)
