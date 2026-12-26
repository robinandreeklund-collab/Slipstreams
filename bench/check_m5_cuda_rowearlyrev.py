"""Reverse arms and permute the order of the 64 transfer groups."""
from check_m5_cuda_rowfetch import main

if __name__=="__main__":
    main("rowearly",reverse=True)
