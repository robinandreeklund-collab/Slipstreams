import sys
from check_m5_cuda_payloadfull import run

if __name__=="__main__":
    run(sys.argv[1],compact=False,grouped=True)
