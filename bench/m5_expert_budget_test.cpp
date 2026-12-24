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
    // Physical ~16 GiB device: default 2600 decimal MB driver floor is
    // stricter than the virtual 16 GiB budget on a 32 GiB device.
    cfg = {16376 * M, 7942 * M, 16376 * M, (16376 - 7942) * M,
           2600000000ull, 2000000000ull, max64, slot, 29, 18, 81};
    const auto physical = expert_budget_plan(cfg);
    assert(physical.limit == 16376 * M && physical.per_layer == 67 && physical.cache_bytes == 1943 * slot);
    assert(physical.available == physical.driver_available);
    // NVML may initially still report the pre-allocation occupancy. Charge
    // the entire reserved slab even when the immediate sample lags or falls.
    const uint64_t predicted = cfg.driver_used + physical.cache_bytes;
    assert(budget_has_margin(cfg.driver_total, std::max(predicted, cfg.driver_used), physical.limit, expert_budget_late));
    assert(!budget_has_margin(cfg.driver_total, std::max(predicted, physical.limit - expert_budget_late + 1), physical.limit, expert_budget_late));
    assert(budget_has_margin(cfg.driver_total, physical.limit - expert_budget_resident_margin, physical.limit, expert_budget_resident_margin));
    assert(!budget_has_margin(cfg.driver_total, physical.limit - expert_budget_resident_margin + 1, physical.limit, expert_budget_resident_margin));
    cfg.driver_used = cfg.driver_total - cfg.driver_floor - 67 * group;
    assert(expert_budget_plan(cfg).per_layer == 67);
    ++cfg.driver_used;
    assert(expert_budget_plan(cfg).per_layer == 66);
    for (int slots : {522, 896, 1024}) assert(expert_budget_warm_rows(32768, 384, slots, 1024, 8) == 0);
    for (int slots : {1025, 1943, 2349}) assert(expert_budget_warm_rows(32768, 384, slots, 1024, 8) == 1024);
    assert(expert_budget_warm_rows(512, 384, 1943, 1024, 8) == 504);
    assert(expert_budget_warm_rows(256, 384, 1943, 1024, 8) == 0);
    assert(expert_budget_warm_rows(16, 8, 1943, 1024, 8) == 8);
    assert(expert_budget_warm_rows(16, 16, 1943, 1024, 8) == 0);
    assert(expert_budget_warm_rows(32768, 0, 1943, 1024, 8) == 0);
    double floor = 2600;
    assert(parse_expert_budget_floor(nullptr, floor) && floor == 2600);
    assert(parse_expert_budget_floor("0", floor) && floor == 0);
    assert(parse_expert_budget_floor("2600", floor) && floor == 2600);
    for (const char *bad : {"", "garbage", "2600oops", "-1", "inf", "nan", "1e9999"})
        assert(!parse_expert_budget_floor(bad, floor) && floor == 2600);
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
