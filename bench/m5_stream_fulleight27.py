"""Dedicated fixed-depth CUDA pilots for the desktop 20 GB expert cache."""
from m5_stream_splitgrid27 import replace_once
from m5_stream_shortfour27 import build
import m5_stream_shortbyte27 as byte
import m5_stream_shortmap27 as probe

lab = byte.lab
src = lab / "wideeos27"


def full(module):
    s,e = module.sources(src)
    return replace_once(s, "e.pt.etot!=2262 && e.pt.etot!=2320 && e.pt.etot!=2378 && e.pt.etot!=2436)", "e.pt.etot!=5974)"), e


if __name__ == "__main__":
    s,e = full(probe)
    dest = lab / "fullmap27"
    dest.mkdir(exist_ok=True)
    (dest/"serve_m5.cu").write_text(s,encoding="utf-8")
    (dest/"m5_scratch27.cu").write_text(e,encoding="utf-8")
    (lab/"build-fullmap27.cmd").write_text(
        (lab/"build-wideeos27.cmd").read_text().replace("wideeos27","fullmap27"),encoding="ascii")
    build("fulleight27",(0,1,2,3,4,5,8,27),inputs=full(byte))
