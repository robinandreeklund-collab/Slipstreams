"""Build an opt-in buffered Windows reader candidate without changing the engine."""
from pathlib import Path

src=Path("engine/m5.cu").read_text(encoding="utf-8")

def once(a,b):
    global src
    if src.count(a)!=1:
        raise ValueError(a)
    src=src.replace(a,b)

once("#include <map>", "#include <map>\n#include <memory>")
once("struct Map {",'''struct M5HandleCloser {
    void operator()(HANDLE h) const noexcept { CloseHandle(h); }
};
using M5Handle = std::unique_ptr<void, M5HandleCloser>;

struct Map {''')
once("    bool open(const std::string &path) {\n        const HANDLE f = CreateFileA(",
     "    bool open(const std::string &path, M5Handle *reader = nullptr) {\n        const HANDLE f = CreateFileA(")
anchor="        CloseHandle(f);\n        return p != nullptr;"
once(anchor,'''        // Reopen the mapped object rather than resolving the path a second time.
        if (reader && p) {
            HANDLE h = ReOpenFile(f, GENERIC_READ, FILE_SHARE_READ, FILE_FLAG_OVERLAPPED);
            if (h == INVALID_HANDLE_VALUE) {
                UnmapViewOfFile(p);
                p = nullptr;
            } else reader->reset(h);
        }
'''+anchor)
once("Map map; bool open = false;", "Map map; M5Handle reader; bool open = false;")
once("if (!s.map.open(path))", "if (!s.map.open(path, file_read ? &s.reader : nullptr))")
once("    bool file_order = false;", "    bool file_order = false, file_read = false;")
once("//   --file-order ", "//   --file-read     read ordered MXFP4 spans into pinned memory with buffered ReadFile\n//   --file-order ")
anchor='        if (a == "--file-order")'
once(anchor,'''        if (a == "--file-read") { e.file_order = e.file_read = true; continue; }
'''+anchor)
anchor="                const bool filled = m5_load_workers(8, [&](const std::atomic<bool> &failed) {"
once(anchor,anchor+'''
                    M5Handle event;
                    if (file_read) {
                        event.reset(CreateEventW(nullptr, TRUE, FALSE, nullptr));
                        if (!event) return false;
                    }''')
anchor="                            const auto *p = shards[x.shard[0]].map.p + x.off[0];"
once(anchor,'''                            if (file_read) {
                                // Each worker owns its event. Never reuse a destination before completion.
                                static_assert(eBYTES <= MAXDWORD);
                                HANDLE h = shards[x.shard[0]].reader.get();
                                OVERLAPPED ov{};
                                ov.Offset = static_cast<DWORD>(x.off[0]);
                                ov.OffsetHigh = static_cast<DWORD>(x.off[0] >> 32);
                                ov.hEvent = event.get();
                                DWORD bytes = 0;
                                if (!h || !ResetEvent(ov.hEvent)) return false;
                                if (!ReadFile(h, elock[li] + (size_t)e * eBYTES, (DWORD)eBYTES, nullptr, &ov)
                                    && GetLastError() != ERROR_IO_PENDING) return false;
                                if (!GetOverlappedResult(h, &ov, &bytes, TRUE) || bytes != eBYTES) return false;
                                ehave[li][e] = 1;
                                continue;
                            }
'''+anchor)
anchor='                if (file_order) fprintf(stderr, "m5: file-order experts'
once(anchor,r'''                if (file_read) {
                    for (auto &s : shards) s.reader.reset();
                    fprintf(stderr, "m5: file-read experts %zu\n", todo.size());
                }
'''+anchor)
Path(".stream-lab").mkdir(exist_ok=True)
Path(".stream-lab/m5_fileread.cu").write_text(src,encoding="utf-8")
