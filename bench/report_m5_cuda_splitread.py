"""Report the loader crossover with split CUDA refill enabled on all arms."""
import sys
from report_m5_cuda_ioorder import report

if __name__=="__main__":
    report(sys.argv[1],read=True,split=True)
