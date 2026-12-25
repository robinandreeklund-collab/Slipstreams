"""Diagnostic sorted file reads into the original pinned buffers, byte-checked on CUDA."""
from pathlib import Path
from build_m5_stream_ioorder import src


def once(a,b):
    global src
    if src.count(a)!=1:
        raise ValueError(a)
    src=src.replace(a,b)


once("#include <windows.h>", "#include <windows.h>\n#include <psapi.h>")
once('strcmp(layout,"single")','strcmp(layout,"read")')
once('if (!strcmp(layout,"sorted")) std::sort','if (single) std::sort')
anchor='                const char *layout = getenv("M5_PILOT_FILL");'
once(anchor,'''                PROCESS_MEMORY_COUNTERS before{},after{};
                IO_COUNTERS io0{},io1{};
                if (!GetProcessMemoryInfo(GetCurrentProcess(),&before,sizeof(before)) ||
                    !GetProcessIoCounters(GetCurrentProcess(),&io0)) die("missing IO baseline");
'''+anchor)
anchor='    e.load(argv[1], release, verify)'
once(anchor,'''    if (const char *mode = getenv("M5_PILOT_FILL"))
        e.file_read = !strcmp(mode, "read");
'''+anchor)
anchor='                fprintf(stderr,"pilot fill %s %zu %.6f'
once(anchor,r'''                if (!GetProcessMemoryInfo(GetCurrentProcess(),&after,sizeof(after)) ||
                    !GetProcessIoCounters(GetCurrentProcess(),&io1)) die("missing IO measurements");
                fprintf(stderr,"io metrics %lu %llu %llu\n",after.PageFaultCount-before.PageFaultCount,
                        io1.ReadOperationCount-io0.ReadOperationCount,io1.ReadTransferCount-io0.ReadTransferCount);
'''+anchor)
Path(".stream-lab/m5_ioread.cu").write_text(src,encoding="utf-8")
