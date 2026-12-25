import sys
from check_m5_cuda_ioorder import run

if __name__=="__main__":
    run(sys.argv[1],"compact",read=True,split=True)
