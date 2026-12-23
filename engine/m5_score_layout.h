#pragma once

#include <algorithm>
#include <cstddef>

// A wide token-path batch ends at TOPK or earlier. Beyond TOPK only the
// verifier's small window can be issued as a batch. Both use the same
// score allocation, with a different row stride before the boundary.
inline std::size_t m5_score_elements(std::size_t batch_rows, int heads, int context, int topk,
                                     int verifier_rows, bool compact) {
    const std::size_t full = batch_rows * context;
    if (!compact) return full * heads;
    const std::size_t short_batch = batch_rows * std::min(context, topk);
    const std::size_t window = std::min(batch_rows, (std::size_t)verifier_rows) * context;
    return std::max(short_batch, window) * heads;
}

inline int m5_score_stride(int context, int topk, bool sparse, bool compact) {
    return compact && !sparse ? std::min(context, topk) : context;
}
