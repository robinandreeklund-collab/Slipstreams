"""Extract Mistral's candidate HTTP hook and wire code for a CPU-only test."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def section(source, first, last):
    begin = source.index(first)
    return source[begin:source.index(last, begin + len(first))]


def write(target):
    cu = (ROOT / "engine/serve_m5.cu").read_text(encoding="utf-8")
    hook = section(cu, "    net.chat_fn = ", "    {\n        cudaDeviceProp pr;")
    hook = hook.replace("net.chat_fn = [](", "net.chat_fn = [&sv, &net](", 1)
    cpu = """
    explicit CpuServer(Tok &tok) : tok(tok) {}
    Tok &tok;
    struct Engine {
        struct Round { int L, n, k; };
        std::vector<Round> sp_rec;
        int n_seen = 0, ctx = 518;
        void use_write() {}
    } e;
    const int ctx = 512, slots = 1;
    bool logit_check = false, keep_use = false, spec = false;
    int ncalls = 0;
    std::string wire;
    void post(const Run &, std::string bytes, bool) { wire += bytes; }
    void send() {}
"""
    with target.open("x", encoding="utf-8", newline="\n") as out:
        out.writelines((
            "struct CpuServer {\n",
            section(cu, "    struct Run {", "    // ---- the next token"),
            cpu,
            section(cu, "    static void frame(", "#ifdef M5_TRACE_DECODE"),
            section(cu, "    struct Turn {", "    void serve("),
            "};\nvoid install(Net &net, CpuServer &sv) {\n", hook, "}\n",
        ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fresh_header", type=Path)
    write(parser.parse_args().fresh_header)
