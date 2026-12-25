from pathlib import Path
import build_m5_stream_w2half
s=Path(".stream-lab/w2half.cu").read_text(encoding="utf-8")
a=s.index('extern "C"')
s=s[:a]+s[a:].replace('t*10;','t*20;').replace(',10)',',20)')
Path(".stream-lab/w2duo.cu").write_text(s,encoding="utf-8")
