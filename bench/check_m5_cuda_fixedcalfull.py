"""Measure calibration cost with fixed depth 1 and no copy."""
from check_m5_cuda_splitgridfull import main

if __name__=="__main__":
    main("fixedcal","skip_cal",(0,1))
