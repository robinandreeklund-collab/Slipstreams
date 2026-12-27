import sys
from check_m5_cuda_widefour27 import profile, compare

if __name__=="__main__":
    owner=sys.argv[1] if len(sys.argv)>1 else None
    profile(owner,gated=True,compact=True,multi=True)
    compare(owner,reverse=False,four=True,wide=True,eight=True,gated=True,compact=True,multi=True)
