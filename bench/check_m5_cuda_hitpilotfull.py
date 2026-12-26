"""Full-budget correctness only. Predicted savings too small for a timing sweep."""
import sys
from check_m5_cuda_hitpilot16 import controls,PANEL,EDGE

if __name__=="__main__":
    for item in PANEL+EDGE:
        base,candidate=controls(item,sys.argv[1] if len(sys.argv)>1 else None,full=True)
        print(item["length"],base["misses"],candidate["misses"],candidate["peak_mib"],flush=True)
