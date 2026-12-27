"""Offline-only generation with the server tokenizer's natural EOS policy."""
from pathlib import Path
from m5_stream_splitgrid27 import replace_once
from m5_stream_scratch27 import main

main(combined=True)
lab=Path(".stream-lab")
src=lab/"widearena27"
dest=lab/"wideeos27"
dest.mkdir(exist_ok=True)
server=replace_once((src/"serve_m5.cu").read_text(encoding="utf-8"),
                    "j->ignore_eos = true;", "j->ignore_eos = false;")
anchor="        std::ifstream f(script); std::string line; int n = 0;"
server=replace_once(server,anchor,r"""
        if (sv.tok.eos.empty()) return 2;
        for (auto v: sv.tok.eos) fprintf(stderr, "m5: stop-id=%u\n", v);
"""+anchor)
(dest/"serve_m5.cu").write_text(server,encoding="utf-8")
(dest/"m5_scratch27.cu").write_bytes((src/"m5_scratch27.cu").read_bytes())
(lab/"build-wideeos27.cmd").write_text(
    (lab/"build-widearena27.cmd").read_text().replace("widearena27","wideeos27"),encoding="ascii")
