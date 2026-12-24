#include "../engine/m5_row2_prepare.h"
#include <cassert>
#include <cstdio>
#include <random>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <Windows.h>
#endif

static void check(const uint8_t *raw, int rows, int words) {
    std::size_t count = 0, simd_count = 0;
    assert(m5_row2_count(raw, rows, words, count));
    assert(m5_row2_count<true>(raw, rows, words, simd_count) && simd_count == count);
    const std::size_t first = 65536 - count;
    std::vector<uint8_t> a((std::size_t)rows*(1+words)+13, 0x99), b(a.size(), 0x33);
    std::vector<uint8_t> x(65536*M5_ROW2_RAW_ROW, 0x7d), y(x);
    assert(m5_pack_row2_into(raw, rows, words, a.data(), a.size(), x.data(), 65536, first, count));
    assert(m5_pack_row2_into<true>(raw, rows, words, b.data(), b.size(), y.data(), 65536, first, count));
    assert(a == b && x == y);
    assert(m5_verify_row2_plane(raw, b.data(), rows, words, y.data(), 65536, first, count));
    b[rows] ^= 0x01;
    assert(!m5_verify_row2_plane(raw, b.data(), rows, words, y.data(), 65536, first, count));
    if (count) {
        const auto before = b;
        assert(!m5_pack_row2_into<true>(raw, rows, words, b.data(), b.size(), y.data(), 65536, first, count-1));
        assert(!m5_pack_row2_into<true>(raw, rows, words, b.data(), b.size(), y.data(), 65536, first+1, count));
        assert(b == before && x == y);
    }
}

int main() {
    std::mt19937 rng(5431);
    for (const int words : {2,5,6,7,31,32}) {
        std::vector<uint8_t> data(99*words*4+1);
        uint8_t *raw = data.data()+1; // unaligned starts
        for (int r = 0; r < 99; ++r) {
            uint8_t *row = raw + r*words*4;
            const uint8_t base = 1+r%251;
            for (int j = 0; j < words*4; ++j) row[j] = base + (rng()%4);
            if (!(r%3)) row[words*4-1] = 0;
            else if (!(r%5)) row[0] = 255;
        }
        check(raw, 99, words);
        for (int v = 0; v < 10000; ++v) {
            uint8_t *row = raw + (v % 98)*words*4;
            for (int j = 0; j < words*4; ++j) row[j] = static_cast<uint8_t>(rng());
            const auto a = m5_row2_bounds<false>(row, words*4), b = m5_row2_bounds<true>(row, words*4);
            assert(a.min == b.min && a.max == b.max);
        }
        std::vector<M5Row2CountTask> a(17, {raw, 99, words}), b(a);
        std::size_t scalar = 0, vector = 0;
        const auto noop = [](const uint8_t *, std::size_t) {};
        assert(m5_row2_count_tasks(a, 1, scalar, noop));
        assert(m5_row2_count_tasks<true>(b, 8, vector, noop) && scalar == vector);
        for (std::size_t i = 0; i < a.size(); ++i) assert(a[i].count == b[i].count && a[i].first == b[i].first);
    }
#ifdef _WIN32
    SYSTEM_INFO info; GetSystemInfo(&info);
    const std::size_t size = info.dwPageSize;
    const auto mem = static_cast<uint8_t *>(VirtualAlloc(nullptr, 2*size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
    assert(mem);
    DWORD protection = 0;
    assert(VirtualProtect(mem+size, size, PAGE_NOACCESS, &protection));
    for (const int words : {6,32}) {
        uint8_t *raw = mem+size-4*words;
        std::fill(raw, mem+size, 119);
        raw[4*words-1] = 122;
        check(raw, 1, words);
        raw[4*words-1] = 123;
        check(raw, 1, words);
    }
    assert(VirtualFree(mem, 0, MEM_RELEASE));
#endif
    std::puts("PASS SIMD count/pack, roundtrip, guarded tails, uint16 escapes and deterministic parallel prefix");
}
