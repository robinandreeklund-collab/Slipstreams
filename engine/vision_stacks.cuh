#pragma once

namespace vision {

// Both checkpoint architectures use a 2x2 spatial merge. Qwen patches
// already arrive in merge-block order, while Pixtral keeps raster order.
inline void validate_patches(const Tensor &patches, int gh, int gw, int patch_dim) {
    if (gh <= 0 || gw <= 0 || (long long)gh * gw * 4 != patches.n || patches.d != patch_dim)
        throw std::runtime_error("Invalid vision patch shape");
}

__global__ void q4_learned_positions(float *x, const float *table, int n, int d,
                                      int gh, int gw, int side) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(n) * d) return;
    int row = int(i / d), channel = int(i % d);
    int merged = row / 4, local = row % 4;
    int y = (merged / gw) * 2 + local / 2;
    int z = (merged % gw) * 2 + local % 2;
    float py = float(y) * (side - 1) / (gh * 2 - 1);
    float pz = float(z) * (side - 1) / (gw * 2 - 1);
    int y0 = int(py), z0 = int(pz);
    int y1 = min(y0 + 1, side - 1), z1 = min(z0 + 1, side - 1);
    float fy = py - y0, fz = pz - z0;
    float a = table[(y0 * side + z0) * d + channel];
    float b = table[(y0 * side + z1) * d + channel];
    float c = table[(y1 * side + z0) * d + channel];
    float v = table[(y1 * side + z1) * d + channel];
    x[i] += (a + (b - a) * fz) * (1.f - fy) + (c + (v - c) * fz) * fy;
}

// Qwen stores Q, K, V in separate contiguous blocks within each projected
// token and uses split-half rotary channels. The same phase rotates Q and K.
__global__ void q4_split_rotate(const float *qkv, float *q, float *k, float *v,
                                int n, int d, int gw, int head_dim) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(n) * d / 2) return;
    int token = int(i / (d / 2));
    int pair = int(i % (d / 2));
    int half = head_dim / 2, j = pair % half;
    int head = pair / half;
    int a = head * head_dim + j, b = a + half;
    int merged = token / 4, local = token % 4;
    int y = (merged / gw) * 2 + local / 2;
    int z = (merged % gw) * 2 + local % 2;
    int quarter = head_dim / 4;
    float phase = (j < quarter ? y : z) * powf(10000.f, -float(j % quarter) / quarter);
    float s, c;
    sincosf(phase, &s, &c);
    const float *src = qkv + size_t(token) * d * 3;
    size_t dst = size_t(token) * d;
    q[dst + a] = src[a] * c - src[b] * s;
    q[dst + b] = src[b] * c + src[a] * s;
    k[dst + a] = src[d + a] * c - src[d + b] * s;
    k[dst + b] = src[d + b] * c + src[d + a] * s;
    v[dst + a] = src[2 * d + a];
    v[dst + b] = src[2 * d + b];
}

inline Tensor encode_q4(Encoder &e, const Tensor &patches, int gh, int gw) {
    constexpr int hidden = 1152, heads = 16, depth = 27, side = 48;
    validate_patches(patches, gh, gw, 3 * 2 * 16 * 16);
    const std::string root = "model.visual.";
    auto linear = [&](const Tensor &x, const std::string &name) {
        return e.linear(x, root + name + ".weight", root + name + ".bias");
    };
    auto norm = [&](const Tensor &x, const std::string &name) {
        return e.norm(x, root + name + ".weight", root + name + ".bias", 1e-6f);
    };
    Tensor x = linear(patches, "patch_embed.proj");
    if (x.n != patches.n || x.d != hidden) throw std::runtime_error("Invalid Qwen patch projection shape");
    {
        Tensor pos = e.weight(root + "pos_embed.weight");
        if (pos.n != side * side || pos.d != hidden) throw std::runtime_error("Invalid Qwen position table shape");
        q4_learned_positions<<<(size_t(x.n) * x.d + 255) / 256, 256, 0, e.stream>>>(
            x.data(), pos.data(), x.n, x.d, gh, gw, side);
        check(cudaGetLastError());
    }
    for (int layer = 0; layer < depth; ++layer) {
        const std::string name = "blocks." + std::to_string(layer);
        {
            Tensor q(x.n, hidden, e.stream), k(x.n, hidden, e.stream), v(x.n, hidden, e.stream);
            {
                Tensor qkv = linear(norm(x, name + ".norm1"), name + ".attn.qkv");
                if (qkv.n != x.n || qkv.d != hidden * 3) throw std::runtime_error("Invalid Qwen QKV shape");
                q4_split_rotate<<<(size_t(x.n) * hidden / 2 + 255) / 256, 256, 0, e.stream>>>(
                    qkv.data(), q.data(), k.data(), v.data(), x.n, hidden, gw, hidden / heads);
                check(cudaGetLastError());
            }
            Tensor attended = e.attention(q, k, v, heads);
            e.add(x, linear(attended, name + ".attn.proj"));
        }
        Tensor ff = linear(norm(x, name + ".norm2"), name + ".mlp.linear_fc1");
        e.gelu(ff, true);
        e.add(x, linear(ff, name + ".mlp.linear_fc2"));
    }
    x = norm(x, "merger.norm");
    // Four consecutive token vectors occupy each merger row already.
    x.n /= 4;
    x.d *= 4;
    x = linear(x, "merger.linear_fc1");
    e.gelu(x, false);
    x = linear(x, "merger.linear_fc2");
    if (x.n != gh * gw || x.d != 2048) throw std::runtime_error("Invalid Qwen projector output shape");
    return x;
}

// Pixtral uses adjacent pairs as the real and imaginary channels. Its height
// frequencies select the even entries of the inverse-frequency table and
// its width frequencies select the odd entries.
__global__ void m5_rotate(float *q, float *k, int n, int d, int width, int head_dim) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(n) * d / 2) return;
    int token = int(i / (d / 2));
    int j = int(i % (head_dim / 2));
    int quarter = head_dim / 4;
    bool height_axis = j < quarter;
    int freq = (j % quarter) * 2 + (height_axis ? 0 : 1);
    int coordinate = height_axis ? token / width : token % width;
    float phase = coordinate * powf(10000.f, -2.f * freq / head_dim);
    float s, c;
    sincosf(phase, &s, &c);
    size_t a = i * 2, b = a + 1;
    float qa = q[a], qb = q[b], ka = k[a], kb = k[b];
    q[a] = qa * c - qb * s;
    q[b] = qb * c + qa * s;
    k[a] = ka * c - kb * s;
    k[b] = kb * c + ka * s;
}

__global__ void m5_swiglu(float *gate, const float *up, size_t count) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    float g = gate[i];
    gate[i] = (g / (1.f + expf(-g))) * up[i];
}

// F.unfold places the spatial offsets of each channel next to each other.
__global__ void m5_merge(const float *x, float *merged, int gh, int gw, int d) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(gh) * gw * d * 4) return;
    int row = int(i / (d * 4)), channel = int(i % (d * 4)) / 4, local = int(i % 4);
    int y = (row / gw) * 2 + local / 2;
    int z = (row % gw) * 2 + local % 2;
    merged[i] = x[(size_t(y) * (gw * 2) + z) * d + channel];
}

inline Tensor encode_m5(Encoder &e, const Tensor &patches, int gh, int gw) {
    constexpr int hidden = 2048, heads = 16, depth = 30;
    validate_patches(patches, gh, gw, 3 * 14 * 14);
    const std::string root = "vision_encoder.";
    Tensor x = e.linear(patches, root + "patch_conv.weight");
    if (x.n != patches.n || x.d != hidden) throw std::runtime_error("Invalid Mistral patch projection shape");
    x = e.norm(x, root + "ln_pre.weight", "", 1e-5f);
    for (int layer = 0; layer < depth; ++layer) {
        const std::string name = root + "transformer.layers." + std::to_string(layer) + ".";
        {
            Tensor norm = e.norm(x, name + "attention_norm.weight", "", 1e-5f);
            Tensor q = e.linear(norm, name + "attention.wq.weight");
            Tensor k = e.linear(norm, name + "attention.wk.weight");
            Tensor v = e.linear(norm, name + "attention.wv.weight");
            if (q.n != x.n || k.n != x.n || v.n != x.n ||
                q.d != hidden || k.d != hidden || v.d != hidden)
                throw std::runtime_error("Invalid Mistral QKV shape");
            m5_rotate<<<(size_t(q.n) * q.d / 2 + 255) / 256, 256, 0, e.stream>>>(
                q.data(), k.data(), q.n, q.d, gw * 2, hidden / heads);
            check(cudaGetLastError());
            Tensor attended = e.attention(q, k, v, heads);
            e.add(x, e.linear(attended, name + "attention.wo.weight"));
        }
        Tensor norm = e.norm(x, name + "ffn_norm.weight", "", 1e-5f);
        Tensor gate = e.linear(norm, name + "feed_forward.w1.weight");
        {
            Tensor up = e.linear(norm, name + "feed_forward.w3.weight");
            if (gate.n != up.n || gate.d != up.d) throw std::runtime_error("Invalid Mistral SwiGLU shape");
            const size_t count = size_t(gate.n) * gate.d;
            m5_swiglu<<<(count + 255) / 256, 256, 0, e.stream>>>(gate.data(), up.data(), count);
            check(cudaGetLastError());
        }
        e.add(x, e.linear(gate, name + "feed_forward.w2.weight"));
    }
    x = e.norm(x, "pre_mm_projector_norm.weight", "", 1e-5f);
    {
        Tensor merged(gh * gw, hidden * 4, e.stream);
        m5_merge<<<(size_t(merged.n) * merged.d + 255) / 256, 256, 0, e.stream>>>(
            x.data(), merged.data(), gh, gw, hidden);
        check(cudaGetLastError());
        x = e.linear(merged, "patch_merger.merging_layer.weight");
    }
    x = e.linear(x, "vision_language_adapter.w_in.weight");
    e.gelu(x, true);
    x = e.linear(x, "vision_language_adapter.w_out.weight");
    if (x.n != gh * gw || x.d != 3072) throw std::runtime_error("Invalid Mistral projector output shape");
    return x;
}

} // namespace vision
