"""Check combined controls at full capacity without timing."""
import sys
from check_m5_cuda_gatehit16 import controls,PANEL,EDGE

if __name__=="__main__":
    for item in PANEL+EDGE:
        controls(item,sys.argv[1] if len(sys.argv)>1 else None,full=True)
