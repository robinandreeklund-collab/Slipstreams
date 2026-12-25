import sys
from check_m5_cuda_halfaudit import run

if __name__=="__main__":
    run(sys.argv[1],combined=True,file_read=True)
