#pragma once

#include <cstddef>

namespace m5 {
// The last generated token is a prediction from the last readable row;
// it need not itself be fed into the engine. Match the HTTP net.h cap.
inline constexpr int context_completion_limit(int context, std::size_t prompt, int requested) {
    if (context < 0 || prompt > static_cast<std::size_t>(context) || requested <= 0) return 0;
    const std::size_t available = static_cast<std::size_t>(context) - prompt + 1;
    return available < static_cast<std::size_t>(requested) ? static_cast<int>(available) : requested;
}

// Physical rows [position, position + width) must fit; subtraction avoids
// signed overflow near a malformed or maximal context limit.
inline constexpr bool context_rows_fit(int context, int position, int width) {
    return position >= 0 && position <= context && width > 0 && width <= context - position;
}
} // namespace m5
