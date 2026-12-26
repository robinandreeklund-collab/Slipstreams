"""Diagnostic 1024-row dense prefix only. Preserve graph keys for narrow widths."""
from pathlib import Path
import sys
timing=sys.argv[1:]==["--timing"]
if timing:
    from m5_stream_grouped_source import grouped_source
    src=grouped_source()
else:
    from m5_stream_payload import src

def change(old,new):
    global src
    if src.count(old)!=1:
        raise ValueError(old)
    src=src.replace(old,new)

anchor="    e.load(argv[1], release, verify);"
change(anchor,"""    if (!sparse4 || !e.prefill_side || !e.exact_tail || e.bmax!=512 || !e.split_refill)
        die("wide prefix pilot requires sparse CLI");
    e.bmax=1024;
"""+anchor)
change("P >= 64 && P <= 512;", "P >= 64 && P <= 1024;")
change("e.batch_width_at(prompt.size(), 0) != 512", "e.batch_width_at(prompt.size(), 0) != 1024")
anchor="        // Only fresh CLI reads with full 512-token chunks before this tail."
change(anchor,"""        if (!visual && limit==1024 && (pos==0 || pos==1024) && left>=1024 &&
            etot>=2*mE && pos+1024<=ctx && pos+1024<=aTOPK) return 1024;
"""+anchor)
if timing:
    change("    e.bmax=1024;",'    if (getenv("M5_WIDE_PREFIX")) e.bmax=1024;')
    change("e.batch_width_at(prompt.size(), 0) != 1024","e.batch_width_at(prompt.size(), 0) != e.bmax")
if __name__=="__main__":
    Path(".stream-lab/m5_widetime.cu" if timing else ".stream-lab/m5_wideprefix.cu").write_text(src,encoding="utf-8")
