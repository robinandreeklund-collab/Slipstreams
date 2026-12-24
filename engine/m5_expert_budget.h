#pragma once

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <limits>

namespace m5 {
constexpr uint64_t expert_budget_mib = 1024ull * 1024;
constexpr uint64_t expert_budget_limit = 16ull * 1024 * expert_budget_mib;
// 16-GiB row2, compact checkpoint and text-only warm/late allocations.
// Measured peak growth after the cache is 719 MiB; reserve a further 481 MiB.
constexpr uint64_t expert_budget_late = 1200ull * expert_budget_mib;
// Cache metadata can consume 48 MiB before the graph and prefill warmup.
constexpr uint64_t expert_budget_resident_margin = 1152ull * expert_budget_mib;
constexpr uint64_t expert_budget_ready_margin = 384ull * expert_budget_mib;
constexpr uint64_t expert_budget_request_margin = 256ull * expert_budget_mib;
constexpr int expert_budget_max_per_layer = 81;

struct ExpertBudgetInput {
    uint64_t driver_total, driver_used, cuda_total, cuda_free;
    uint64_t driver_floor, cuda_reserve, explicit_cache_cap;
    uint64_t slot_bytes;
    int layers, min_per_layer, max_per_layer;
};

struct ExpertBudgetPlan {
    bool telemetry_valid = false;
    uint64_t limit = 0, physical_available = 0, driver_available = 0, cuda_available = 0, available = 0;
    uint64_t cache_bytes = 0;
    int per_layer = 0;
};

// Only auto mode uses strict parsing of the existing decimal MB floor.
inline bool parse_expert_budget_floor(const char *text, double &floor) {
    if (!text) return true; // preserve the configured default
    char *end = nullptr;
    errno = 0;
    const double value = std::strtod(text, &end);
    if (end == text || *end || errno == ERANGE || !std::isfinite(value) || value < 0) return false;
    floor = value;
    return true;
}

// Warm the normal two-layer reserve. If there is no eligible HTTP prompt
// or no normal loan capacity, remain on the already warmed token path.
inline constexpr int expert_budget_warm_rows(int context, int long_from, int slots, int normal_floor, int group) {
    if (long_from <= 0 || context <= long_from || slots <= normal_floor || group <= 0) return 0;
    return std::min(context - 1, 1024) / group * group;
}

inline constexpr uint64_t budget_subtract(uint64_t a, uint64_t b) {
    return a >= b ? a - b : 0;
}

inline constexpr bool budget_has_margin(uint64_t total, uint64_t used, uint64_t limit, uint64_t margin) {
    return total > 0 && used > 0 && limit > 0 && limit <= total && used <= limit && margin <= limit - used;
}

inline constexpr ExpertBudgetPlan expert_budget_plan(ExpertBudgetInput in) {
    ExpertBudgetPlan plan;
    if (!in.driver_total || !in.driver_used || in.driver_used > in.driver_total || !in.cuda_total || in.cuda_free > in.cuda_total ||
        in.layers <= 0 || !in.slot_bytes || in.slot_bytes > std::numeric_limits<uint64_t>::max() / static_cast<uint64_t>(in.layers) ||
        in.min_per_layer <= 0 || in.max_per_layer < in.min_per_layer) return plan;
    plan.telemetry_valid = true;
    plan.limit = std::min(expert_budget_limit, in.driver_total);
    plan.physical_available = budget_subtract(budget_subtract(plan.limit, in.driver_used), expert_budget_late);
    plan.driver_available = budget_subtract(budget_subtract(in.driver_total, in.driver_used), in.driver_floor);
    plan.cuda_available = budget_subtract(in.cuda_free, in.cuda_reserve);
    plan.available = std::min(std::min(plan.physical_available, plan.driver_available), std::min(plan.cuda_available, in.explicit_cache_cap));
    const uint64_t group = static_cast<uint64_t>(in.layers) * in.slot_bytes;
    const uint64_t per_layer = std::min<uint64_t>(std::min(in.max_per_layer, expert_budget_max_per_layer), plan.available / group);
    if (per_layer < static_cast<uint64_t>(in.min_per_layer)) return plan;
    plan.per_layer = static_cast<int>(per_layer);
    plan.cache_bytes = per_layer * group;
    return plan;
}
} // namespace m5
