"""Diagnostic GPU CLI. Preserve every destination, reorder only read-only file I/O."""
from pathlib import Path

src=Path("engine/m5.cu").read_text(encoding="utf-8")

def once(a,b):
    global src
    if src.count(a)!=1:
        raise ValueError(a)
    src=src.replace(a,b)


anchor="                // The release uses lexical IDs."
once(anchor,'''                const char *layout = getenv("M5_PILOT_FILL");
                if (!layout || (strcmp(layout,"stock") && strcmp(layout,"single") && strcmp(layout,"sorted")))
                    die("invalid fill mode");
                if (todo.size()!=14848 || !map_experts || file_order) die("unsupported fill layout");
                const bool single = strcmp(layout,"stock")!=0;
'''+anchor)
if src.count("if (file_order) {")!=2:
    raise ValueError("unexpected file order branches")
src=src.replace("if (file_order) {","if (single) {")
anchor="                    std::sort(todo.begin(), todo.end(),"
once(anchor,'                    if (!strcmp(layout,"sorted")) '+anchor.lstrip())
anchor="                packed_experts = todo.size();"
once(anchor,r'''                fprintf(stderr,"pilot fill %s %zu %.6f\n",layout,todo.size(),
                        std::chrono::duration<double>(std::chrono::steady_clock::now()-f0).count());
'''+anchor)
from m5_stream_fill_audit import instrument
src=instrument(src)
Path(".stream-lab/m5_ioorder.cu").write_text(src,encoding="utf-8")
