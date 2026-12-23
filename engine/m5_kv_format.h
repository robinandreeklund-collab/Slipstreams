#pragma once

#include <cstdint>

#ifdef __CUDACC__
#define M5_KV_HD __host__ __device__
#else
#define M5_KV_HD
#endif

// These are bits of an already rounded, finite E4M3 value, not a new
// quantization. The two reserved E4M3 codes are never emitted by e4m3_rne.
M5_KV_HD constexpr uint8_t m5_kv_e4m3_code(uint32_t bits) {
    const uint32_t magnitude = bits & 0x7fffffffu;
    const uint32_t sign = (bits >> 24) & 0x80u;
    if (!magnitude) return (uint8_t)sign;
    const int exponent = (int)(magnitude >> 23) - 127;
    if (exponent >= -6)
        return (uint8_t)(sign | ((uint32_t)(exponent + 7) << 3) | ((magnitude >> 20) & 7u));
    // E4M3 subnormal magnitudes 1..7 times 2^-9. For rounded values the
    // shift ranges from 21 to 23, and the result is an integer.
    return (uint8_t)(sign | (((magnitude & 0x7fffffu) | 0x800000u) >> (14 - exponent)));
}

M5_KV_HD constexpr uint32_t m5_kv_e4m3_bits(uint8_t code) {
    const uint32_t sign = (uint32_t)(code & 0x80u) << 24;
    const uint32_t exponent = (code >> 3) & 15u;
    const uint32_t mantissa = code & 7u;
    if (exponent) return sign | ((exponent + 120u) << 23) | (mantissa << 20);
    if (!mantissa) return sign;
    const uint32_t leading = mantissa >= 4 ? 2 : mantissa >= 2 ? 1 : 0;
    return sign | ((118u + leading) << 23) | ((mantissa << (23u - leading)) & 0x7fffffu);
}

static_assert(m5_kv_e4m3_bits(0x80) == 0x80000000u, "signed zero");
static_assert(m5_kv_e4m3_code(m5_kv_e4m3_bits(0x07)) == 0x07, "largest subnormal");
static_assert(m5_kv_e4m3_code(m5_kv_e4m3_bits(0xfe)) == 0xfe, "largest negative finite code");

#undef M5_KV_HD
