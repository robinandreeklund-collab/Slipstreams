#pragma once

#include <algorithm>
#include <cstddef>
#include <numeric>

inline int m5_wide_score_step(int context, std::size_t score_elements) {
    const int stride = (context + 31) / 32 * 32;
    return std::max(16, std::min(1024, (int)(score_elements / stride / 16 * 16)));
}

// Every internal query tile ends on both an original score-launch cut
// and a product tile boundary, so the existing scorer sees the same rows.
inline int m5_wide_query_tile(int requested, int context, std::size_t score_elements, int product_tile) {
    const int align = std::lcm(product_tile, m5_wide_score_step(context, score_elements));
    return std::max(align, requested / align * align);
}

inline int m5_wide_query_capacity(int requested, int cap, int widest_piece, int start, int end,
                                  std::size_t score_elements, int product_tile) {
    if (widest_piece >= end - start)
        return std::min(cap, m5_wide_query_tile(requested, end, score_elements, product_tile));
    // A read split into pieces may encounter additional score strides.
    // End positions have a score stride divisible by 32, so inspect each
    // possible one and reserve enough for the largest resulting tile.
    int rows = 0;
    for (int context = (start + 8 + 31) / 32 * 32; context <= (end + 31) / 32 * 32; context += 32)
        rows = std::max(rows, std::min(cap, m5_wide_query_tile(requested, context, score_elements, product_tile)));
    return rows;
}

struct M5MtpTile {
    int rows, pos, keys, embedding, embeddings, state;
    bool prefix;
};

// Every key uses the trunk row and the embedding of the following token.
// On an append, the first trunk row is the separately saved prefix state.
inline M5MtpTile m5_wide_mtp_tile(int p0, int piece, int offset, int width, bool append, bool next) {
    const int n = std::min(width, piece - offset);
    const bool final = offset + n == piece;
    const bool prefix = append && offset == 0;
    return {n, p0 + offset, final && !append && !next ? n - 1 : n,
            append ? offset : offset + 1, final && !append ? n - 1 : n,
            append ? std::max(0, offset - 1) : offset, prefix};
}
