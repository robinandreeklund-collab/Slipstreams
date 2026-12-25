import sys
from check_m5_cuda_sparsect import run
from check_m5_cuda_sparsewide import EXE
from report_m5_cuda_sparsegrid import trials

if __name__=="__main__":
    run(sys.argv[1],exe=EXE,schedule=lambda: trials(True),compact=True)
