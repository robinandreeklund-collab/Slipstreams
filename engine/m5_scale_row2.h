#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>
#if defined(_M_X64) || defined(__SSE2__)
#include <emmintrin.h>
inline constexpr bool M5_ROW2_SSE2_AVAILABLE = true;
#else
inline constexpr bool M5_ROW2_SSE2_AVAILABLE = false;
#endif

// Every row has one base byte and one packed byte per four native E8M0
// scales. Base zero is reserved for an escape row: the first two packed
// bytes then carry a little-endian index in the shared raw-row table.
constexpr int M5_ROW2_RAW_ROW = 128;
constexpr std::size_t M5_ROW2_MAX_EXCEPTIONS = 65536;

#if defined(__CUDACC__)
#define M5_ROW2_INLINE __host__ __device__ __forceinline__
#else
#define M5_ROW2_INLINE inline
#endif

M5_ROW2_INLINE uint32_t m5_row2_scale_word(const uint8_t *packed, int rows, int words, int row, int word,
                                          const uint8_t *exceptions) {
    const uint32_t base = packed[row];
    const uint8_t *delta = packed + rows + (std::size_t)row * words;
    if (!base) {
        const uint32_t index = delta[0] | ((uint32_t)delta[1] << 8);
        const uint8_t *p = exceptions + (std::size_t)index * M5_ROW2_RAW_ROW + 4 * word;
        return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
    }
    const uint32_t d = delta[word];
    const uint32_t spread = (d & 0x03u) | ((d & 0x0cu) << 6) | ((d & 0x30u) << 12) | ((d & 0xc0u) << 18);
    // Every individual exponent is <=255; this addition cannot carry
    // from one byte to its neighbour.
    return base * 0x01010101u + spread;
}

// Decode kernels reuse one row's scale address for several FP4 words.
// Resolve the escape once; a normal row then needs one byte and a bit shift.
struct M5Row2ScaleRow {
    const uint8_t *data;
    uint8_t base;
    M5_ROW2_INLINE M5Row2ScaleRow(const uint8_t *packed, int rows, int words, int row, const uint8_t *exceptions)
        : data(packed + rows + (std::size_t)row * words), base(packed[row]) {
        if (!base) {
            const uint32_t index = data[0] | ((uint32_t)data[1] << 8);
            data = exceptions + (std::size_t)index * M5_ROW2_RAW_ROW;
        }
    }
    M5_ROW2_INLINE uint8_t operator[](int group) const {
        return base ? (uint8_t)(base + ((data[group / 4] >> (2 * (group & 3))) & 3)) : data[group];
    }
};

M5_ROW2_INLINE uint8_t m5_row2_scale_byte(const uint8_t *packed, int rows, int words, int row, int group,
                                         const uint8_t *exceptions) {
    return M5Row2ScaleRow(packed, rows, words, row, exceptions)[group];
}

// Keep both expert halves equal. Each plane is aligned for the original
// 16-byte code transfer and 256-byte loan/slot alignment.
constexpr std::size_t m5_row2_scale_plane_bytes(int hidden, int latent) {
    const std::size_t w1 = (std::size_t)hidden * (1 + latent / 128);
    const std::size_t w2 = (std::size_t)latent * (1 + hidden / 128);
    return ((w1 > w2 ? w1 : w2) + 255) / 256 * 256;
}
#undef M5_ROW2_INLINE

// The disk representation is always the original native tensor, regardless
// of the chosen host/card storage size. Subtraction avoids range overflow.
inline bool m5_row2_raw_part_valid(uint64_t offset, uint64_t bytes, uint64_t expected,
                                  uint64_t header, uint64_t file_size) {
    return bytes == expected && offset >= header && offset <= file_size && bytes <= file_size - offset;
}

struct M5Row2Bounds { uint8_t min, max; };

template<bool Simd>
inline M5Row2Bounds m5_row2_bounds(const uint8_t *p, int columns) {
#if defined(_M_X64) || defined(__SSE2__)
    if constexpr (Simd) {
        if (columns == 24 || columns == 128) {
            __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p)), hi = lo;
            if (columns == 24) {
                // W1 has only eight bytes after the first vector. Duplicate
                // those bytes to avoid both over-reading and min with zeros.
                const __m128i tail = _mm_loadl_epi64(reinterpret_cast<const __m128i *>(p + 16));
                const __m128i v = _mm_unpacklo_epi64(tail, tail);
                lo = _mm_min_epu8(lo, v); hi = _mm_max_epu8(hi, v);
            } else {
                for (int offset = 16; offset < 128; offset += 16) {
                    const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i *>(p + offset));
                    lo = _mm_min_epu8(lo, v); hi = _mm_max_epu8(hi, v);
                }
            }
            // Only the lowest byte is read. It never uses the zero-filled
            // bytes introduced beyond the active lanes by these shifts.
            lo = _mm_min_epu8(lo, _mm_srli_si128(lo, 8)); hi = _mm_max_epu8(hi, _mm_srli_si128(hi, 8));
            lo = _mm_min_epu8(lo, _mm_srli_si128(lo, 4)); hi = _mm_max_epu8(hi, _mm_srli_si128(hi, 4));
            lo = _mm_min_epu8(lo, _mm_srli_si128(lo, 2)); hi = _mm_max_epu8(hi, _mm_srli_si128(hi, 2));
            lo = _mm_min_epu8(lo, _mm_srli_si128(lo, 1)); hi = _mm_max_epu8(hi, _mm_srli_si128(hi, 1));
            return {static_cast<uint8_t>(_mm_cvtsi128_si32(lo)), static_cast<uint8_t>(_mm_cvtsi128_si32(hi))};
        }
    }
#endif
    const auto bounds = std::minmax_element(p, p + columns);
    return {*bounds.first, *bounds.second};
}

// Production writer: count first, then assign each matrix a disjoint range
// of a preallocated global raw-row table. No temporary weight matrix and
// no mutation if the supplied range or count is invalid.
template<bool Simd = false>
inline bool m5_row2_count(const uint8_t *native, int rows, int words, std::size_t &count) {
    if (!native || rows <= 0 || words < 2 || words > M5_ROW2_RAW_ROW / 4) return false;
    count = 0;
    const int columns = words * 4;
    for (int r = 0; r < rows; ++r) {
        const uint8_t *p = native + (std::size_t)r * columns;
        const M5Row2Bounds bounds = m5_row2_bounds<Simd>(p, columns);
        if (!bounds.min || bounds.max - bounds.min > 3) ++count;
    }
    return true;
}

template<bool Simd = false>
inline bool m5_pack_row2_into(const uint8_t *native, int rows, int words,
                              uint8_t *packed, std::size_t capacity,
                              uint8_t *exceptions, std::size_t table_rows,
                              std::size_t first, std::size_t count) {
    std::size_t actual = 0;
    if (!packed || !m5_row2_count<Simd>(native, rows, words, actual) || actual != count ||
        capacity < (std::size_t)rows * (1 + words) || table_rows > M5_ROW2_MAX_EXCEPTIONS ||
        first > table_rows || count > table_rows - first || (count && !exceptions)) return false;
    std::fill(packed, packed + capacity, (uint8_t)0);
    const int columns = words * 4;
    std::size_t index = first;
    for (int r = 0; r < rows; ++r) {
        const uint8_t *p = native + (std::size_t)r * columns;
        const M5Row2Bounds bounds = m5_row2_bounds<Simd>(p, columns);
        const uint8_t base = bounds.min;
        uint8_t *delta = packed + rows + (std::size_t)r * words;
        if (!base || bounds.max - base > 3) {
            if (index - first >= count) return false;
            delta[0] = (uint8_t)index;
            delta[1] = (uint8_t)(index >> 8);
            uint8_t *raw = exceptions + index * M5_ROW2_RAW_ROW;
            std::copy(p, p + columns, raw);
            std::fill(raw + columns, raw + M5_ROW2_RAW_ROW, (uint8_t)0);
            ++index;
        } else {
            packed[r] = base;
            for (int w = 0; w < words; ++w)
                for (int j = 0; j < 4; ++j) delta[w] |= (uint8_t)((p[4 * w + j] - base) << (2 * j));
        }
    }
    return index == first + count;
}

inline bool m5_verify_row2_plane(const uint8_t *native, const uint8_t *packed, int rows, int words,
                                const uint8_t *exceptions, std::size_t table_rows, std::size_t first, std::size_t count) {
    if (first > table_rows || count > table_rows - first) return false;
    if (!native || !packed || rows <= 0 || words < 2 || words > M5_ROW2_RAW_ROW / 4) return false;
    for (int r = 0; r < rows; ++r) {
        if (!packed[r]) {
            const uint8_t *d = packed + rows + (std::size_t)r * words;
            const std::size_t index = d[0] | ((std::size_t)d[1] << 8);
            if (!exceptions || index < first || index - first >= count) return false;
        }
        const M5Row2ScaleRow decoded(packed, rows, words, r, exceptions);
        for (int w = 0; w < words; ++w) {
            const uint32_t word = m5_row2_scale_word(packed, rows, words, r, w, exceptions);
            for (int j = 0; j < 4; ++j) {
                const uint8_t value = native[((std::size_t)r * words + w)*4+j];
                if (decoded[4*w+j] != value || (uint8_t)(word >> (8*j)) != value) return false;
            }
        }
    }
    return true;
}

// CPU writer for the standalone probe. Append each exceptional row once,
// padded to 128 bytes, so all expert matrices can share one raw table.
// Validate the full exception index range before changing either output.
inline bool m5_pack_row2_scales(const uint8_t *native, int rows, int words, std::vector<uint8_t> &packed,
                                std::vector<uint8_t> &exceptions) {
    std::size_t count = 0;
    if (exceptions.size() % M5_ROW2_RAW_ROW || !m5_row2_count(native, rows, words, count)) return false;
    const std::size_t first = exceptions.size() / M5_ROW2_RAW_ROW;
    if (first > M5_ROW2_MAX_EXCEPTIONS || count > M5_ROW2_MAX_EXCEPTIONS - first) return false;
    packed.resize((std::size_t)rows * (1 + words));
    exceptions.resize((first + count) * M5_ROW2_RAW_ROW);
    return m5_pack_row2_into(native, rows, words, packed.data(), packed.size(), exceptions.data(), first + count, first, count);
}
