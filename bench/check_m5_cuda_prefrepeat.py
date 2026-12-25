"""Reverse the independent timing order and retain GPU telemetry."""
import sys
from check_m5_cuda_prefcheck import run

if __name__=="__main__":
    run(sys.argv[1],False,repeat=True)
