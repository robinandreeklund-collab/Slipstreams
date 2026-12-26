// DeltaNet's output in a wide launch: its norm and gate (k4_gdn_fin) and the rounding for the out product (k4_emit_ww) in one block, so the output is
// read once and not written again. Include after q4_gate.cuh.
// <<<B, 128>>>: a block a column, a warp a value head of each of the eight pieces (four heads each).
__global__ void __launch_bounds__(128) k4_gdn_round(const float *proj, int stride, const float *gnorm, const float *go, const float *sign, signed char *x8, float *xtw) { PDL_WAIT();
    static_assert(gOUT == 4096 && gLD == 128, "eight pieces of four heads");
    __shared__ __align__(16) float xs[4096]; const int b = blockIdx.x, i0 = threadIdx.x * 4, lane = threadIdx.x & 31; float v[8][4] = {};
    const float4 gn = *(const float4 *)(gnorm + lane * 4);
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const float4 g = *(const float4 *)(sign + m * 512 + i0), u = *(const float4 *)(go + (size_t)b * gOUT + m * 512 + i0), z = *(const float4 *)(proj + (size_t)b * stride + gCONV + m * 512 + i0);
        float n[4] = {u.x * u.x, u.y * u.y, u.z * u.z, u.w * u.w};
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1)                     // k4_gdn_fin's tree: values 64 apart, 32, 16, 8, 4, 2, 1
            #pragma unroll
            for (int e = 0; e < 4; ++e) n[e] = __fadd_rn(n[e], __shfl_xor_sync(0xffffffffu, n[e], d));
        const float on = (n[0] + n[2]) + (n[1] + n[3]), f = 1.0f / sqrtf(on / gLD + eps);
        const float a[4] = {gn.x * (u.x * f) * sigm(z.x), gn.y * (u.y * f) * sigm(z.y), gn.z * (u.z * f) * sigm(z.z), gn.w * (u.w * f) * sigm(z.w)};
        const float q[4] = {__fmul_rn(a[0], g.x), __fmul_rn(a[1], g.y), __fmul_rn(a[2], g.z), __fmul_rn(a[3], g.w)};
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            #pragma unroll
            for (int e = 0; e < 4; ++e) v[j][e] = (0x6996u >> (j & m) & 1) ? v[j][e] - q[e] : v[j][e] + q[e];
    }
    rot_round8(v, xs, [&](int j) { return x8 + (size_t)b * 4096 + j * 512; }, [&](int j) { return xtw + (size_t)b * XTW + j * 2; }, [](int) { return true; });
}
