#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdlib>
#include <cublas_v2.h>
#include <math_constants.h>
#include <cmath>
#include <cstddef>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>

namespace vision {

inline void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("vision CUDA: ") + cudaGetErrorString(status));
}

inline void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("vision cuBLAS status " + std::to_string(int(status)));
}

struct Tensor {
    int n = 0, d = 0;
    std::shared_ptr<float> storage;

    Tensor() = default;
    Tensor(int rows, int cols, cudaStream_t stream) : n(rows), d(cols) {
        if (n <= 0 || d <= 0)
            throw std::runtime_error("vision: invalid tensor dimensions");
        float* p = nullptr;
        check(cudaMallocAsync(reinterpret_cast<void**>(&p), size() * sizeof(float), stream));
        storage = std::shared_ptr<float>(p, [stream](float* ptr) { cudaFreeAsync(ptr, stream); });
    }

    size_t size() const { return size_t(n) * d; }
    float* data() const { return storage.get(); }
};

static __global__ void add_kernel(float* x, const float* y, size_t count) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += size_t(gridDim.x) * blockDim.x)
        x[i] += y[i];
}

static __global__ void bias_kernel(float* x, const float* b, size_t count, int d) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += size_t(gridDim.x) * blockDim.x)
        x[i] += b[i % d];
}

static __global__ void gelu_kernel(float* x, size_t count, bool approximate) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += size_t(gridDim.x) * blockDim.x) {
        float a = x[i];
        x[i] = approximate
            ? 0.5f * a * (1.0f + tanhf(0.7978845608f * (a + 0.044715f * a * a * a)))
            : 0.5f * a * (1.0f + erff(a * 0.7071067812f));
    }
}

static __device__ float reduce_sum(float value, float* buffer) {
    int t = threadIdx.x;
    buffer[t] = value;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step /= 2) {
        if (t < step) buffer[t] += buffer[t + step];
        __syncthreads();
    }
    value = buffer[0];
    __syncthreads();
    return value;
}

static __global__ void norm_kernel(const float* x, float* y, const float* w,
                                   const float* b, int d, float eps) {
    __shared__ float buffer[256];
    size_t offset = size_t(blockIdx.x) * d;
    float mean = 0.0f;
    if (b) {
        float s = 0.0f;
        for (int i = threadIdx.x; i < d; i += blockDim.x) s += x[offset + i];
        mean = reduce_sum(s, buffer) / d;
    }
    float squares = 0.0f;
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float a = x[offset + i] - mean;
        squares += a * a;
    }
    float scale = rsqrtf(reduce_sum(squares, buffer) / d + eps);
    for (int i = threadIdx.x; i < d; i += blockDim.x)
        y[offset + i] = (x[offset + i] - mean) * scale * w[i] + (b ? b[i] : 0.0f);
}

static __global__ void softmax_kernel(float* scores, int keys) {
    __shared__ float buffer[256];
    size_t offset = size_t(blockIdx.x) * keys;
    int t = threadIdx.x;
    float maximum = -CUDART_INF_F;
    for (int i = t; i < keys; i += blockDim.x) maximum = fmaxf(maximum, scores[offset + i]);
    buffer[t] = maximum;
    __syncthreads();
    for (int step = blockDim.x / 2; step > 0; step /= 2) {
        if (t < step) buffer[t] = fmaxf(buffer[t], buffer[t + step]);
        __syncthreads();
    }
    maximum = buffer[0];
    __syncthreads();
    float sum = 0.0f;
    for (int i = t; i < keys; i += blockDim.x) {
        float a = expf(scores[offset + i] - maximum);
        scores[offset + i] = a;
        sum += a;
    }
    float inv_sum = 1.0f / reduce_sum(sum, buffer);
    for (int i = t; i < keys; i += blockDim.x) scores[offset + i] *= inv_sum;
}

static __global__ void interleave_heads_kernel(float* out, const float* packed,
                                               size_t count, int rows, int d, int head_dim) {
    for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         i < count; i += size_t(gridDim.x) * blockDim.x) {
        size_t row = i / d;
        int col = i % d;
        out[i] = packed[(size_t(col / head_dim) * rows + row) * head_dim + col % head_dim];
    }
}

inline unsigned blocks_for(size_t count) {
    size_t blocks = (count + 255) / 256;
    return static_cast<unsigned>(blocks > 65535 ? 65535 : blocks);
}

// Original checkpoint bytes stay packed until the GEMM consumes them.
struct PackedMatrix {
    Tensor buffer;
    int rows, cols;
};

static __global__ void cast_bf16(const float *src, __nv_bfloat16 *dst, size_t count) {
    for (size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x; i < count;
         i += size_t(gridDim.x)*blockDim.x)
        dst[i] = __float2bfloat16_rn(src[i]);
}

struct Encoder {
    cudaStream_t stream = nullptr;
    cublasHandle_t blas = nullptr;
    std::function<PackedMatrix(const std::string&)> loader;
    const bool bf16 = [] {
        const char *mode = std::getenv("SLIP_VISION_BF16");
        return mode && std::string(mode) == "1";
    }();

    Encoder() {
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        try {
            check(cublasCreate(&blas));
            check(cublasSetStream(blas, stream));
            check(cublasSetMathMode(blas, bf16 ? CUBLAS_DEFAULT_MATH : CUBLAS_PEDANTIC_MATH));
        } catch (...) {
            if (blas) cublasDestroy(blas);
            cudaStreamDestroy(stream);
            throw;
        }
    }
    ~Encoder() {
        loader = nullptr;
        cudaStreamSynchronize(stream);
        cublasDestroy(blas);
        cudaStreamDestroy(stream);
    }
    Encoder(const Encoder&) = delete;
    Encoder& operator=(const Encoder&) = delete;

    Tensor weight(const std::string& key);

    Tensor linear(const Tensor& x, const std::string& fullkey, const std::string& biaskey = "") {
        PackedMatrix packed{};
        Tensor w;
        if (bf16) packed = loader(fullkey);
        else w = weight(fullkey);
        const int rows = bf16 ? packed.rows : w.n;
        const int cols = bf16 ? packed.cols : w.d;
        if (!x.data() || x.d != cols || rows <= 0)
            throw std::runtime_error("vision: incompatible linear weight " + fullkey);
        Tensor b;
        if (!biaskey.empty()) {
            b = weight(biaskey);
            if (!b.data() || b.size() != size_t(rows))
                throw std::runtime_error("vision: incompatible linear bias " + biaskey);
        }
        Tensor y(x.n, rows, stream);
        float alpha = 1.0f, beta = 0.0f;
        // Row-major y = x * w^T, interpreted as column-major y^T = w * x^T.
        if (bf16) {
            Tensor input(1, int((x.size()+1)/2), stream);
            cast_bf16<<<blocks_for(x.size()), 256, 0, stream>>>(
                x.data(), reinterpret_cast<__nv_bfloat16*>(input.data()), x.size());
            check(cudaGetLastError());
            check(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, x.n, cols,
                               &alpha, packed.buffer.data(), CUDA_R_16BF, cols,
                               input.data(), CUDA_R_16BF, cols, &beta, y.data(), CUDA_R_32F,
                               rows, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        } else {
            check(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, rows, x.n, cols,
                              &alpha, w.data(), cols, x.data(), cols, &beta, y.data(), rows));
        }
        if (b.data()) {
            bias_kernel<<<blocks_for(y.size()), 256, 0, stream>>>(y.data(), b.data(), y.size(), y.d);
            check(cudaGetLastError());
        }
        return y;
    }

    Tensor norm(const Tensor& x, const std::string& fullkey, const std::string& bias = "",
                float eps = 1e-6f) {
        Tensor w = weight(fullkey);
        if (!x.data() || !w.data() || w.size() != size_t(x.d) || !(eps > 0.0f))
            throw std::runtime_error("vision: incompatible norm weight " + fullkey);
        Tensor b;
        if (!bias.empty()) {
            b = weight(bias);
            if (!b.data() || b.size() != size_t(x.d))
                throw std::runtime_error("vision: incompatible norm bias " + bias);
        }
        Tensor y(x.n, x.d, stream);
        norm_kernel<<<x.n, 256, 0, stream>>>(x.data(), y.data(), w.data(), b.data(), x.d, eps);
        check(cudaGetLastError());
        return y;
    }

    Tensor attention(const Tensor& q, const Tensor& k, const Tensor& v, int heads) {
        if (!q.data() || !k.data() || !v.data() || heads <= 0 || q.d % heads ||
            q.d != k.d || k.d != v.d || k.n != v.n || q.n > 2147483647 / heads)
            throw std::runtime_error("vision: incompatible attention tensors");
        int head_dim = q.d / heads;
        // Bound the score workspace for screenshots. Each tile still sees all keys.
        const int tile = (std::min)(q.n, (std::max)(1, (64*1024*1024 / heads) / k.n));
        Tensor scores(heads * tile, k.n, stream);
        Tensor packed(q.n, q.d, stream);
        Tensor out(q.n, q.d, stream);
        float scale = 1.0f / std::sqrt(float(head_dim)), one = 1.0f, zero = 0.0f;
        // Each score matrix is column-major [keys, queries], contiguous per head.
        // Q, K and V are row-major [tokens, heads * head_dim].
        for (int first = 0; first < q.n; first += tile) {
            const int count = (std::min)(tile, q.n - first);
            check(cublasSgemmStridedBatched(
                blas, CUBLAS_OP_T, CUBLAS_OP_N, k.n, count, head_dim,
                &scale, k.data(), k.d, head_dim, q.data() + first*q.d, q.d, head_dim,
                &zero, scores.data(), k.n, static_cast<long long>(k.n) * count, heads));
            softmax_kernel<<<heads * count, 256, 0, stream>>>(scores.data(), k.n);
            check(cudaGetLastError());
            // Keep the batched outputs disjoint, then restore interleaved row-major head order.
            check(cublasSgemmStridedBatched(
                blas, CUBLAS_OP_N, CUBLAS_OP_N, head_dim, count, k.n,
                &one, v.data(), v.d, head_dim, scores.data(), k.n,
                static_cast<long long>(k.n) * count, &zero, packed.data() + first*head_dim, head_dim,
                static_cast<long long>(q.n) * head_dim, heads));
        }
        interleave_heads_kernel<<<blocks_for(out.size()), 256, 0, stream>>>(
            out.data(), packed.data(), out.size(), q.n, q.d, head_dim);
        check(cudaGetLastError());
        return out;
    }

    void add(Tensor& x, const Tensor& y) {
        if (!x.data() || !y.data() || x.n != y.n || x.d != y.d)
            throw std::runtime_error("vision: incompatible residual tensors");
        add_kernel<<<blocks_for(x.size()), 256, 0, stream>>>(x.data(), y.data(), x.size());
        check(cudaGetLastError());
    }

    void gelu(Tensor& x, bool tanh_approx) {
        if (!x.data()) throw std::runtime_error("vision: empty GELU input");
        gelu_kernel<<<blocks_for(x.size()), 256, 0, stream>>>(x.data(), x.size(), tanh_approx);
        check(cudaGetLastError());
    }
};

} // namespace vision
