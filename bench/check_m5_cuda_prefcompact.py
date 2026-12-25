"""Independent prefill check using the existing 65-slot fixed16 budget."""
import sys
from check_m5_cuda_prefcheck import run

if __name__=="__main__":
    run(sys.argv[1],True,compact=True)
