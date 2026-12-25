"""Diagnostic sorted file reads into the original pinned buffers, byte-checked on CUDA."""
from pathlib import Path
from build_m5_stream_ioorder import src


def once(a,b):
    global src
    if src.count(a)!=1:
        raise ValueError(a)
    src=src.replace(a,b)


once("#include <windows.h>", "#include <windows.h>\n#include <psapi.h>")
anchor="    bool open(const std::string &path) {\n        const HANDLE f = CreateFileA("
once(anchor,'''    HANDLE reader = INVALID_HANDLE_VALUE;
    bool open(const std::string &path, bool keep_reader=false) {
        const HANDLE f = CreateFileA(''')
anchor="        CloseHandle(f);\n        return p != nullptr;"
once(anchor,'''        if (keep_reader && p) {
            reader=ReOpenFile(f,GENERIC_READ,FILE_SHARE_READ,FILE_FLAG_OVERLAPPED);
            if (reader==INVALID_HANDLE_VALUE) die("cannot open expert reader");
        }
'''+anchor)
once("if (!s.map.open(path))", "if (!s.map.open(path,true))")
once('strcmp(layout,"single")','strcmp(layout,"read")')
once('if (!strcmp(layout,"sorted")) std::sort','if (single) std::sort')
anchor='                const char *layout = getenv("M5_PILOT_FILL");'
once(anchor,'''                PROCESS_MEMORY_COUNTERS before{},after{};
                IO_COUNTERS io0{},io1{};
                if (!GetProcessMemoryInfo(GetCurrentProcess(),&before,sizeof(before)) ||
                    !GetProcessIoCounters(GetCurrentProcess(),&io0)) die("missing IO baseline");
'''+anchor)
anchor="                const bool filled = m5_load_workers(8, [&](const std::atomic<bool> &failed) {"
once(anchor,'''                const bool read_mode=!strcmp(layout,"read");
'''+anchor+'''
                    struct Event {
                        HANDLE h=nullptr;
                        ~Event(){ if(h) CloseHandle(h); }
                    } event;
                    if (read_mode && !(event.h=CreateEventW(nullptr,TRUE,FALSE,nullptr))) return false;''')
anchor="                            const auto *p = shards[x.shard[0]].map.p + x.off[0];"
once(anchor,'''                            if (read_mode) {
                                const HANDLE file=shards[x.shard[0]].map.reader;
                                OVERLAPPED ov{};
                                ov.Offset=static_cast<DWORD>(x.off[0]);
                                ov.OffsetHigh=static_cast<DWORD>(x.off[0]>>32);
                                ov.hEvent=event.h;
                                DWORD bytes=0;
                                if (!ResetEvent(event.h)) return false;
                                if (!ReadFile(file,elock[li]+(size_t)e*eBYTES,(DWORD)eBYTES,nullptr,&ov)
                                        && GetLastError()!=ERROR_IO_PENDING) return false;
                                if (!GetOverlappedResult(file,&ov,&bytes,TRUE) || bytes!=eBYTES) return false;
                                ehave[li][e]=1;
                                continue;
                            }
'''+anchor)
anchor='                fprintf(stderr,"pilot fill %s %zu %.6f'
once(anchor,r'''                for (auto &s:shards) {
                    if (s.map.reader==INVALID_HANDLE_VALUE || !CloseHandle(s.map.reader)) die("reader cleanup failed");
                    s.map.reader=INVALID_HANDLE_VALUE;
                }
                if (!GetProcessMemoryInfo(GetCurrentProcess(),&after,sizeof(after)) ||
                    !GetProcessIoCounters(GetCurrentProcess(),&io1)) die("missing IO measurements");
                fprintf(stderr,"io metrics %lu %llu %llu\n",after.PageFaultCount-before.PageFaultCount,
                        io1.ReadOperationCount-io0.ReadOperationCount,io1.ReadTransferCount-io0.ReadTransferCount);
'''+anchor)
Path(".stream-lab/m5_ioread.cu").write_text(src,encoding="utf-8")
