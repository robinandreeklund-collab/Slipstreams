"""Eight high-demand trunk layers selected from dense GPU profiles."""
from m5_stream_shortfour27 import build

if __name__=="__main__":
    build("wideeight27",(0,1,2,3,4,5,8,27),wide=True)
