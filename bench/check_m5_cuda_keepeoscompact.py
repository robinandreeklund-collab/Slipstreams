import sys
from check_m5_cuda_comboeos import run

if __name__=="__main__":
    run(sys.argv[1],True,file_read=True,balanced=True,retain=True)
