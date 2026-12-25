"""Run the fresh standalone CLI on the fixed16 budget."""
import sys
from check_m5_cuda_prefcold import run

if __name__=="__main__":
    run(sys.argv[1],"compact")
