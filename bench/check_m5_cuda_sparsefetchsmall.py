"""Check grid sensitivity at 65 expert places per layer under 16 GiB."""
from check_m5_cuda_sparsefetch16 import main

if __name__=="__main__":
    main(small=True)
