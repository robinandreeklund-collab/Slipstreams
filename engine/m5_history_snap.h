#pragma once

#include <cstddef>

// Snapshots after consecutive positions share the preceding history rows.
// A compact array stores the last (conv-2) initial rows and the new inputs.
inline std::size_t m5_history_snap_rows(int capacity, int conv, bool compact) {
    return compact ? (std::size_t)capacity + conv - 2 : (std::size_t)capacity * (conv - 1);
}

inline std::size_t m5_history_snap_offset(int accepted, int conv, bool compact) {
    return (std::size_t)(accepted - 1) * (compact ? 1 : conv - 1);
}
