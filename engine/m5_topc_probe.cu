// Standalone top-C ranking differential and CUDA-event microbenchmark.
// Build with the dimensions and -fmad=false -DM5_FLOAT_SUMS of the server.
#define M5_NO_MAIN
#include "m5.cu"
#include <array>
#include <random>
#include <vector>

namespace {
using namespace m5;
constexpr int max_rows = 16, max_values = 262144, max_C = 64;

template <class T> struct Device {
    T *p = nullptr;
    explicit Device(size_t n) { CK(cudaMalloc((void **)&p, n * sizeof(T))); }
    ~Device() { CK(cudaFree(p)); }
    Device(const Device &) = delete;
    Device &operator=(const Device &) = delete;
};
float from_bits(uint32_t bits) { float value; memcpy(&value, &bits, 4); return value; }
void launch(bool warp, dim3 gr, const float *v, const int *ix, int n, int C, float *ov, int *oi, int vs, int os) {
    if (warp) k_topc_warp<<<gr, 1024>>>(v, ix, n, C, ov, oi, vs, os);
    else k_topc<<<gr, 1024>>>(v, ix, n, C, ov, oi, vs, os);
}
struct Result { std::vector<float> values; std::vector<int> ids; };
struct TopProbe {
    static constexpr int input_stride = max_values + 19;
    static constexpr int output_stride = (max_values + 1023) / 1024 * max_C + 7;
    Device<float> v{(size_t)max_rows * input_stride}, out0{(size_t)max_rows * output_stride}, out1{(size_t)max_rows * output_stride};
    Device<int> ix{(size_t)max_rows * input_stride}, id0{(size_t)max_rows * output_stride}, id1{(size_t)max_rows * output_stride};
    std::mt19937 rng{1729};

    void input(int rows, int n, int mode) {
        constexpr std::array<uint32_t, 16> special = {0, 0x80000000u, 0x3f800000u, 0xbf800000u,
            0x7f800000u, 0xff800000u, 0x7fc00000u, 0xffc00001u, 0x7f800001u, 0xff800002u,
            0x00000001u, 0x80000001u, 0x00800000u, 0x80800000u, 0x7f7fffffu, 0xff7fffffu};
        std::vector<float> values((size_t)rows * input_stride, from_bits(0x55aaaa55u));
        std::vector<int> ids((size_t)rows * input_stride, -1);
        for (int r = 0; r < rows; ++r) for (int i = 0; i < n; ++i) {
            const size_t j = (size_t)r * input_stride + i;
            if (mode == 0) values[j] = (float)(int(rng() % 100000) - 50000) / 1024.f;
            else if (mode == 1) values[j] = 1.f;
            else if (mode == 2) values[j] = from_bits(special[rng() % special.size()]);
            else if (mode == 3) values[j] = from_bits((uint32_t)rng());
            else values[j] = from_bits(i % 97 == 0 ? special[i % special.size()] : 0x3f800000u + rng() % 256);
            ids[j] = mode == 1 ? i / 2 : (int)(rng() % 131071);
        }
        CK(cudaMemcpy(v.p, values.data(), values.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(ix.p, ids.data(), ids.size() * sizeof(int), cudaMemcpyHostToDevice));
    }
    static Result read(float *values, int *ids, size_t count) {
        Result r; r.values.resize(count); r.ids.resize(count);
        CK(cudaMemcpy(r.values.data(), values, count * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(r.ids.data(), ids, count * sizeof(int), cudaMemcpyDeviceToHost));
        return r;
    }
    static bool equal(const Result &a, const Result &b) {
        return a.values.size() == b.values.size() && a.ids == b.ids &&
               !memcmp(a.values.data(), b.values.data(), a.values.size() * sizeof(float));
    }
    bool direct(int rows, int n, int C, bool indexed) {
        const int nb = (n + 1023) / 1024, os = nb * C + 7;
        const size_t count = (size_t)rows * os;
        for (int mode : {0, 1}) {
            auto *out = mode ? out1.p : out0.p;
            auto *ids = mode ? id1.p : id0.p;
            CK(cudaMemset(out, 0xa5, count * sizeof(float)));
            CK(cudaMemset(ids, 0xa5, count * sizeof(int)));
            launch(mode != 0, dim3(nb, rows), v.p, indexed ? ix.p : nullptr, n, C, out, ids, input_stride, os);
        }
        auto a = read(out0.p, id0.p, count), b = read(out1.p, id1.p, count);
        if (!equal(a, b)) return false;
        for (int r = 0; r < rows; ++r) for (int i = nb * C; i < os; ++i) {
            const size_t j = (size_t)r * os + i;
            uint32_t bits; memcpy(&bits, &a.values[j], 4);
            if (bits != 0xa5a5a5a5u || (uint32_t)a.ids[j] != 0xa5a5a5a5u) return false;
        }
        return true;
    }
    std::pair<float *, int *> chain(bool warp, int rows, int n, int C, bool indexed) {
        const float *values = v.p; const int *ids = indexed ? ix.p : nullptr;
        int stride = input_stride, k = 0;
        for (;;) {
            const int nb = (n + 1023) / 1024, os = nb * C;
            float *out = k ? out1.p : out0.p; int *oi = k ? id1.p : id0.p;
            launch(warp, dim3(nb, rows), values, ids, n, C, out, oi, stride, os);
            if (nb == 1) return {out, oi};
            values = out; ids = oi; n = stride = os; k ^= 1;
        }
    }
    bool verify_chain(int rows, int n, int C, bool indexed) {
        auto a = chain(false, rows, n, C, indexed); const Result ref = read(a.first, a.second, (size_t)rows * C);
        auto b = chain(true, rows, n, C, indexed); return equal(ref, read(b.first, b.second, (size_t)rows * C));
    }
    float timing(bool warp, int rows, int C) {
        constexpr int rounds = 8;
        cudaEvent_t begin, end; CK(cudaEventCreate(&begin)); CK(cudaEventCreate(&end));
        CK(cudaEventRecord(begin));
        for (int i = 0; i < rounds; ++i) chain(warp, rows, max_values, C, false);
        CK(cudaEventRecord(end)); CK(cudaEventSynchronize(end));
        float ms; CK(cudaEventElapsedTime(&ms, begin, end)); CK(cudaEventDestroy(begin)); CK(cudaEventDestroy(end));
        return ms / rounds;
    }
};
} // namespace

int main() {
    TopProbe probe;
    int checks = 0;
    for (int mode = 0; mode < 5; ++mode) for (int n : {1, 31, 32, 33, 63, 64, 65, 1023, 1024, 1025, 2049, 16384, max_values}) {
        const int rows = n == max_values ? 2 : 16;
        probe.input(rows, n, mode);
        for (int C : {1, 20, 32, 63, 64}) for (bool indexed : {false, true}) {
            if (!probe.direct(rows, n, C, indexed) || !probe.verify_chain(rows, n, C, indexed)) {
                fprintf(stderr, "topc mismatch mode=%d rows=%d n=%d C=%d indexed=%d\n", mode, rows, n, C, indexed); return 2;
            }
            checks += 2;
        }
    }
    for (int rows : {1, 2, 4, 8, 16}) {
        probe.input(rows, max_values, 0);
        for (int C : {1, 20, 64}) {
            if (!probe.verify_chain(rows, max_values, C, false)) { fprintf(stderr, "topc chain mismatch rows=%d C=%d\n", rows, C); return 2; }
            ++checks;
            std::vector<float> t[2];
            for (int i = 0; i <= 12; ++i) for (int j = 0; j < 2; ++j) {
                const int mode = j ^ (i & 1); const float ms = probe.timing(mode != 0, rows, C);
                if (i) t[mode].push_back(ms);
            }
            for (auto &v : t) std::sort(v.begin(), v.end());
            printf("topc timing rows=%d C=%d base_ms=%.6f warp_ms=%.6f\n", rows, C, t[0][6], t[1][6]);
        }
    }
    printf("PASS %d bitwise topc output/order/guard and hierarchical chain comparisons\n", checks);
    return 0;
}
