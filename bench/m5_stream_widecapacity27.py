"""Cache capacity sweep with split grid and credit enabled on the offline server."""
from pathlib import Path
from m5_stream_splitgrid27 import main, replace_once

def generate():
    main(combined=True)
    lab=Path(".stream-lab")
    src=lab/"widecombo27"
    dest=lab/"widecapacity27"
    dest.mkdir(exist_ok=True)
    server=replace_once((src/"serve_m5.cu").read_text(encoding="utf-8"),
        "e.pt.etot!=2262","(e.pt.etot!=2262 && e.pt.etot!=2320 && e.pt.etot!=2378 && e.pt.etot!=2436)")
    (dest/"serve_m5.cu").write_text(server,encoding="utf-8")
    (dest/"m5_splitgrid27.cu").write_bytes((src/"m5_splitgrid27.cu").read_bytes())
    (lab/"build-widecapacity27.cmd").write_text(
        (lab/"build-widecombo27.cmd").read_text().replace("widecombo27","widecapacity27"),encoding="ascii")

if __name__=="__main__":
    generate()
