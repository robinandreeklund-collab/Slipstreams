"""Extract M5's wire, token emission and end-of-turn methods for a CPU-only test."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def section(source, first, last):
    begin = source.index(first)
    return source[begin:source.index(last, begin + len(first))]


def extract(target):
    cu = (ROOT / "engine/serve_m5.cu").read_text(encoding="utf-8")
    net = (ROOT / "engine/net.h").read_text(encoding="utf-8")
    parts = (
        section(net, "struct Job {", "struct Outgoing"),
        "struct CpuServer {\n",
        section(cu, "    struct Run {", "    // ---- the next token"),
        r"""
    Tok tok;
    struct Engine {
        struct Round { int L, n, k; };
        std::vector<Round> sp_rec;
        int n_seen = 0, ctx = 262;
        void use_write() {}
    } e;
    const int ctx = 256;
    bool logit_check = false, keep_use = false, spec = false;
    int ncalls = 0;
    std::string wire;
    void post(const Run &, std::string bytes, bool) { wire += bytes; }
    void send() {}
""",
        section(cu, "    static void frame(", "#ifdef M5_TRACE_DECODE"),
        section(cu, "    struct Turn {", "    void serve("),
        "};\n",
    )
    with target.open("x", encoding="utf-8", newline="\n") as out:
        out.writelines(parts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fresh_header", type=Path)
    extract(parser.parse_args().fresh_header)
