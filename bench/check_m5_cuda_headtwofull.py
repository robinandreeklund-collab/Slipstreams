"""Two-row I8 output head with all-logit CUDA checks in traced controls."""
from check_m5_cuda_splitgridfull import main

if __name__=="__main__":
    main("headtwo","headtwo",(0,1))
