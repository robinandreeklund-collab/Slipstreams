import sys
from report_m5_cuda_ioorder import report

if __name__=="__main__":
    report(sys.argv[1] if len(sys.argv)>1 else "full",read=True)
