import sys
from check_m5_cuda_widegate16 import main

if __name__=="__main__":
    main(sys.argv[1] if len(sys.argv)>1 else None,extended=True)
