// The large weights, from their files to the card. Eight threads read pieces of 8 MB into pinned memory and send each
// on from there, while the rest of the engine is still being set up. A file that Windows keeps in memory arrives about
// as fast as memory can be read; one thread that reads a tensor and then copies it from ordinary memory took 6 s for 18 GB.
#pragma once
#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
struct CardLoad {
    static constexpr size_t PIECE = (size_t)8 << 20;
    struct Piece { std::string file; unsigned long long off; size_t n; char *dst; };
    std::deque<Piece> todo; std::vector<std::thread> th; std::mutex mx; std::condition_variable cv; bool last = false; std::atomic<bool> bad{false};
    void add(const std::string &path, unsigned long long off, void *dst, size_t n) {
        if (th.empty()) { int dev = 0; CK(cudaGetDevice(&dev)); last = false; const int T = getenv("LOAD_THREADS") ? std::max(1, atoi(getenv("LOAD_THREADS"))) : 8; for (int t = 0; t < T; ++t) th.emplace_back([this, dev] { run(dev); }); }
        { std::lock_guard<std::mutex> g(mx); for (size_t o = 0; o < n; o += PIECE) todo.push_back({path, off + o, n - o < PIECE ? n - o : PIECE, (char *)dst + o}); }
        cv.notify_all();
    }
    void run(int dev) {
        CK(cudaSetDevice(dev)); char *pin; CK(cudaHostAlloc((void **)&pin, 2 * PIECE, cudaHostAllocDefault)); cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
        cudaEvent_t e[2]; for (auto &x : e) CK(cudaEventCreateWithFlags(&x, cudaEventDisableTiming));
        std::string open; HANDLE f = INVALID_HANDLE_VALUE; Piece p;
        for (int b = 0;; b ^= 1) {
            { std::unique_lock<std::mutex> g(mx); cv.wait(g, [&] { return last || !todo.empty(); }); if (todo.empty()) break; p = std::move(todo.front()); todo.pop_front(); }
            if (bad) continue;
            if (open != p.file) { if (f != INVALID_HANDLE_VALUE) CloseHandle(f); open = p.file; f = CreateFileA(open.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr); }
            OVERLAPPED ov = {}; ov.Offset = (DWORD)p.off; ov.OffsetHigh = (DWORD)(p.off >> 32); DWORD got = 0; char *m = pin + b * PIECE;
            CK(cudaEventSynchronize(e[b]));                  // this buffer's last piece has left it
            if (f == INVALID_HANDLE_VALUE || !ReadFile(f, m, (DWORD)p.n, &got, &ov) || got != p.n) { if (!bad.exchange(true)) fprintf(stderr, "cannot read %s\n", p.file.c_str()); continue; }
            CK(cudaMemcpyAsync(p.dst, m, p.n, cudaMemcpyHostToDevice, s)); CK(cudaEventRecord(e[b], s));
        }
        CK(cudaStreamSynchronize(s)); for (auto &x : e) CK(cudaEventDestroy(x)); CK(cudaStreamDestroy(s)); CK(cudaFreeHost(pin)); if (f != INVALID_HANDLE_VALUE) CloseHandle(f);
    }
    void finish() {                                          // after this everything is on the card
        { std::lock_guard<std::mutex> g(mx); last = true; } cv.notify_all();
        for (auto &t : th) t.join(); th.clear(); if (bad) exit(1);
    }
    ~CardLoad() { if (!th.empty()) finish(); }
};
