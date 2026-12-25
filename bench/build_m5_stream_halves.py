"""Diagnostic split transfers: start the normal W1 kernel while W2 is in flight."""
from pathlib import Path
import sys

standalone = __name__=="__main__" and sys.argv[1:]==["--standalone"]
docs = __name__=="__main__" and sys.argv[1:]==["--docs"]
if docs:
    from build_m5_stream_prefside import src
elif standalone:
    src=Path("engine/m5.cu").read_text(encoding="utf-8")
else:
    from build_m5_stream_prefcheck import src


def once(anchor, replacement):
    global src
    if src.count(anchor) != 1:
        raise ValueError(anchor)
    src = src.replace(anchor, replacement)


if standalone:
    if src.count('if (a == "--split-refill")')!=1:
        raise ValueError("missing split refill support")
    Path(".stream-lab/m5_halfaudit.cu").write_text(src,encoding="utf-8")
else:
    anchor="    e.setup(longest +"
    once(anchor,"""    e.split_refill = getenv("M5_HALVES") != nullptr;
    if (e.split_refill && (e.exp_mode || e.share_exp || e.time_forks || e.pre_trace || !e.pre_side))
        die("unsupported split configuration");
"""+anchor)
    anchor='    if (at.size()<2) die("short response");'
    once(anchor,'    fprintf(stderr,"half sites %d %d\\n",int(e.split_refill),e.half_sites);\n'+anchor)
    name="halfdocs" if docs else "halves"
    Path(f".stream-lab/m5_resident_{name}.cu").write_text(src,encoding="utf-8")
