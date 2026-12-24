// CPU-only exact integer boundary regression for automatic 16 GiB expert budgets.
#include "../engine/m5_expert_budget.h"
#include <cassert>
#include <iostream>

namespace {
using namespace m5;
constexpr uint64_t M = expert_budget_mib, slot = 3203072, group = 29 * slot;
constexpr uint64_t max64 = std::numeric_limits<uint64_t>::max();
constexpr ExpertBudgetInput input(uint64_t used) {
    return {32607 * M, used, 32607 * M, 24 * 1024 * M, 18220ull * 1000000, 2000000000, max64, slot, 29, 18, 81};
}
constexpr uint64_t maximum_used = expert_budget_limit - expert_budget_late - 81 * group;
static_assert(expert_budget_plan(input(7939 * M)).per_layer == 81);
static_assert(expert_budget_plan(input(7944 * M)).cache_bytes == 2349 * slot);
static_assert(expert_budget_plan(input(maximum_used)).per_layer == 81);
static_assert(expert_budget_plan(input(maximum_used + 1)).per_layer == 80);
static_assert(!budget_has_margin(0, 0, expert_budget_limit, 0));
static_assert(!budget_has_margin(32607 * M, 0, expert_budget_limit, 0));
static_assert(budget_has_margin(32607 * M, expert_budget_limit - expert_budget_ready_margin, expert_budget_limit, expert_budget_ready_margin));
static_assert(!budget_has_margin(32607 * M, expert_budget_limit - expert_budget_ready_margin + 1, expert_budget_limit, expert_budget_ready_margin));
}

int main() {
    auto cfg = input(7939 * M);
    // Each constraint individually crosses the exact boundary by one byte.
    for (int n = 18; n <= 81; ++n) {
        cfg = input(1 * M);
        cfg.explicit_cache_cap = n * group;
        assert(expert_budget_plan(cfg).per_layer == n);
        --cfg.explicit_cache_cap;
        assert(expert_budget_plan(cfg).per_layer == (n > 18 ? n - 1 : 0));
        cfg = input(1 * M);
        cfg.cuda_free = cfg.cuda_reserve + n * group;
        assert(expert_budget_plan(cfg).per_layer == n);
        --cfg.cuda_free;
        assert(expert_budget_plan(cfg).per_layer == (n > 18 ? n - 1 : 0));
        cfg = input(1 * M);
        cfg.driver_floor = cfg.driver_total - cfg.driver_used - n * group;
        assert(expert_budget_plan(cfg).per_layer == n);
        ++cfg.driver_floor;
        assert(expert_budget_plan(cfg).per_layer == (n > 18 ? n - 1 : 0));
        cfg = input(expert_budget_limit - expert_budget_late - n * group);
        assert(expert_budget_plan(cfg).per_layer == n);
        ++cfg.driver_used;
        assert(expert_budget_plan(cfg).per_layer == (n > 18 ? n - 1 : 0));
    }
    cfg = input(7939 * M);
    cfg.max_per_layer = 68;
    assert(expert_budget_plan(cfg).per_layer == 68);
    cfg = input(7939 * M);
    cfg.explicit_cache_cap = 5912592385ull;
    assert(expert_budget_plan(cfg).per_layer == 63);
    cfg.cuda_total = 0;
    assert(!expert_budget_plan(cfg).telemetry_valid);
    cfg = input(7939 * M); cfg.cuda_free = cfg.cuda_total + 1;
    assert(!expert_budget_plan(cfg).telemetry_valid);
    cfg = input(0);
    assert(!expert_budget_plan(cfg).telemetry_valid);
    cfg = input(1 * M); cfg.slot_bytes = max64;
    assert(!expert_budget_plan(cfg).telemetry_valid);
    cfg = input(1 * M); cfg.driver_total = 0;
    assert(!expert_budget_plan(cfg).telemetry_valid);
    cfg = input(14 * 1024 * M);
    assert(expert_budget_plan(cfg).telemetry_valid && expert_budget_plan(cfg).per_layer == 0);
    // Simulate physical occupancy through the full range of the nominal budget.
    int previous = 81;
    for (uint64_t used = M; used <= expert_budget_limit; used += M) {
        cfg = input(used);
        const auto plan = expert_budget_plan(cfg);
        assert(plan.telemetry_valid && plan.per_layer <= previous);
        assert(plan.cache_bytes <= plan.physical_available && plan.cache_bytes <= plan.cuda_available && plan.cache_bytes <= plan.driver_available);
        if (plan.per_layer) assert(used + plan.cache_bytes + expert_budget_late <= plan.limit);
        previous = plan.per_layer;
    }
    std::cout << "exact expert budget boundary and monotonic tests passed\n";
}
