#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {
constexpr int threads = 1024;
struct Value { uint32_t bits; int id; };
using Block = std::array<Value, threads>;

float scalar(uint32_t bits) {
    float x;
    std::memcpy(&x, &bits, sizeof(x));
    return x;
}
bool better(Value a, Value b) {
    const float x = scalar(a.bits), y = scalar(b.bits);
    return x > y || (x == y && a.id < b.id);
}
bool equal(Value a, Value b) { return a.bits == b.bits && a.id == b.id; }
void shared_stage(Block &block, int k, int j) {
    for (int t = 0; t < threads; ++t) {
        const int p = t ^ j;
        if (p > t && ((t & k) == 0 ? better(block[p], block[t]) : better(block[t], block[p])))
            std::swap(block[t], block[p]);
    }
}
void warp_stage(Block &block, int k, int j) {
    assert(j < 32);
    const Block before = block;
    for (int t = 0; t < threads; ++t) {
        const int p = t ^ j;
        assert(t / 32 == p / 32);
        const bool want_better = ((t & j) == 0) == ((t & k) == 0);
        if (want_better ? better(before[p], before[t]) : better(before[t], before[p]))
            block[t] = before[p];
    }
}
void verify_block(Block reference) {
    Block candidate = reference;
    int block_barriers = 0;
    for (int k = 2; k <= threads; k <<= 1) {
        if ((k >> 1) >= 32) ++block_barriers;
        for (int j = k >> 1; j; j >>= 1) {
            shared_stage(reference, k, j);
            if (j >= 32) { shared_stage(candidate, k, j); ++block_barriers; }
            else warp_stage(candidate, k, j);
            assert(std::equal(reference.begin(), reference.end(), candidate.begin(), equal));
        }
    }
    assert(block_barriers == 20);
}
std::vector<Value> top(std::vector<Value> values, int C, bool warp) {
    const size_t groups = (values.size() + threads - 1) / threads;
    std::vector<Value> result(groups * C);
    for (size_t block = 0; block < groups; ++block) {
        Block b;
        for (size_t t = 0; t < threads; ++t) {
            const size_t i = block * threads + t;
            b[t] = i < values.size() ? values[i] : Value{0xff800000u, 0x7fffffff};
        }
        for (int k = 2; k <= threads; k <<= 1)
            for (int j = k >> 1; j; j >>= 1)
                if (warp && j < 32) warp_stage(b, k, j); else shared_stage(b, k, j);
        std::copy_n(b.begin(), C, result.begin() + block * C);
    }
    return result;
}
std::vector<Value> chain(std::vector<Value> v, int C, bool warp) {
    while (v.size() > threads) v = top(std::move(v), C, warp);
    return top(std::move(v), C, warp);
}
} // namespace

int main() {
    std::mt19937 rng(1729);
    constexpr std::array<uint32_t, 16> special = {0, 0x80000000u, 0x3f800000u, 0xbf800000u,
        0x7f800000u, 0xff800000u, 0x7fc00000u, 0xffc00001u, 0x7f800001u, 0xff800002u,
        0x00000001u, 0x80000001u, 0x00800000u, 0x80800000u, 0x7f7fffffu, 0xff7fffffu};
    int checks = 0;
    for (int test = 0; test < 512; ++test) {
        Block b;
        const int count = 1 + (int)(rng() % threads);
        for (int i = 0; i < threads; ++i) {
            if (i >= count) b[i] = {0xff800000u, 0x7fffffff};
            else {
                const uint32_t bits = test % 4 == 0 ? special[rng() % special.size()] :
                    test % 4 == 1 ? 0x3f800000u : test % 4 == 2 ? (uint32_t)rng() : (uint32_t)(0x3f800000u + (rng() % 256));
                b[i] = {bits, test % 3 == 0 ? i : (int)(rng() % 127)};
            }
        }
        verify_block(b);
        ++checks;
    }
    // Entire hierarchical ranking, including tails and non-contiguous IDs.
    int chains = 0;
    for (int n : {1, 31, 32, 33, 63, 64, 65, 1023, 1024, 1025, 2049, 16384, 262144}) {
        std::vector<Value> v(n);
        for (int i = 0; i < n; ++i) v[i] = {i % 79 == 0 ? special[i % special.size()] : (uint32_t)rng(), (int)(rng() % 131071)};
        for (int C : {1, 20, 64}) {
            const auto reference = chain(v, C, false), candidate = chain(v, C, true);
            assert(std::equal(reference.begin(), reference.end(), candidate.begin(), equal));
            ++chains;
        }
    }
    std::printf("PASS %d blocks x 55 complete bitonic stages, %d hierarchical chains; includes NaN payloads, signed zero, duplicate IDs, tails and 262144 logits\n", checks, chains);
}
