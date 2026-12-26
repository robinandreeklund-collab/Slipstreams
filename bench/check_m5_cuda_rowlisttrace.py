"""Replay verifier counts using noncontiguous paired device pointer lists."""
from check_m5_cuda_rowearlytrace import main,replay

if __name__=="__main__":
    main("rowlist",replay=replay)
