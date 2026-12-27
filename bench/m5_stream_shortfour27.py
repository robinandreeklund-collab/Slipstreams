"""Scale the validated two-layer pilot without modifying the original binary."""
from pathlib import Path
from m5_stream_splitgrid27 import replace_once
import m5_stream_shortbyte27 as base

def build(name,layers,wide=False,inputs=None):
    if not layers or len(set(layers))!=len(layers) or not all(0<=li<28 for li in layers):
        raise ValueError("invalid layer set")
    n=len(layers)
    dest=base.lab/name
    dest.mkdir(exist_ok=True)
    s,e=inputs if inputs is not None else (base.sources(base.lab/"wideeos27") if wide else (base.s,base.e))
    e=replace_once(e,"pilot_li[2]={2,4}","pilot_li[%d]={%s}"%(n,",".join(map(str,layers))))
    for symbol in ("pilot_valid","pilot_count","pilot_dev"):
        e=replace_once(e,symbol+"[2]",f"{symbol}[{n}]")
    e=replace_once(e,"return !pilot_on ? -1 : li==pilot_li[0]?0:li==pilot_li[1]?1:-1;",
                   "if(pilot_on) for(int i=0;i<%d;i++) if(li==pilot_li[i]) return i; return -1;"%n)
    for begin,end in (("    m5::pilot_on=atoi(byte27)","    fprintf(stderr,\"byte27 mode="),
                      ("                    const auto begin27=","                    const double repair_ms="),
                      ("                    unsigned stats[2][4];","                        auto v=stats[i];")):
        a=s.index(begin)
        b=s.index(end,a)
        body=replace_once(s[a:b],"i<2;",f"i<{n};").replace("stats[2][4]",f"stats[{n}][4]")
        s=s[:a]+body+s[b:]
    (dest/"serve_m5.cu").write_text(s,encoding="utf-8")
    (dest/"m5_scratch27.cu").write_text(e,encoding="utf-8")
    (base.lab/f"build-{name}.cmd").write_text(
        (base.lab/"build-shortbyte27.cmd").read_text().replace("shortbyte27",name),encoding="ascii")

if __name__=="__main__":
    build("shortfour27",(0,1,2,4))
