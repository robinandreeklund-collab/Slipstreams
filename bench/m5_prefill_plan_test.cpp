#include "../engine/m5_prefill_plan.h"
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>

namespace {
bool equal(const M5PrefillPlan &a, const M5PrefillPlan &b) {
    return a.loan == b.loan && a.q == b.q && a.extended == b.extended &&
           a.config.page_tasks == b.config.page_tasks && a.config.dense_rows == b.config.dense_rows &&
           a.config.attention_rows == b.config.attention_rows && a.config.mtp_rows == b.config.mtp_rows &&
           a.config.bank == b.config.bank;
}

// Exhaust every Q in the independent policy order, rather than doing the
// production binary search. This catches changes in preference or failure.
template<class Probe>
M5PrefillPlan exhaustive(int rows, int qmax, bool shrink, bool may_extend, Probe probe) {
    const M5PrefillConfig profiles[] = {{}, {512, 16384, 4096, 4096, 0}};
    const int banks[] = {0, 64, 32};
    const int qmin = shrink ? std::min(qmax, 256) : qmax;
    const auto fit = [&](int lo, int hi, bool extended) {
        for (int q = qmax; q >= qmin; q -= 128)
            for (int p = lo; p < hi; ++p) for (int bank : banks) {
                auto cfg = profiles[p]; cfg.bank = bank;
                const int n = probe(cfg, q, extended);
                if (n) return M5PrefillPlan{cfg, q, n, extended};
            }
        return M5PrefillPlan{};
    };
    if (rows <= 8192) {
        for (int p = 0; p < 2; ++p) for (int floor = 0; floor < (may_extend ? 2 : 1); ++floor) {
            auto plan = fit(p, p + 1, floor != 0);
            if (plan.loan) return plan;
        }
    } else {
        auto normal = fit(0, 2, false);
        auto extended = may_extend ? fit(0, 2, true) : M5PrefillPlan{};
        return extended.q > normal.q ? extended : normal;
    }
    return {};
}
} // namespace

int main() {
    std::mt19937 rng(1729);
    int checks = 0;
    for (int i = 0; i < 4096; ++i) {
        const int rows = 8 * (1 + rng() % 4096);
        const int qmax = 128 * (1 + rng() % 56);
        const int slots = 897 + rng() % 5500;
        const int missing = 1 + rng() % 512;
        const int base = rng() % 1600;
        const int growth = 1 + rng() % 12;
        const bool shrink = rng() & 1, may_extend = rng() & 1;
        const auto probe = [&](const M5PrefillConfig &c, int q, bool extended) {
            const int work = base + (c.page_tasks ? rows / 100 : rows / 55) + growth * (q / 128);
            const int buffer = c.bank ? 2 * std::min(c.bank, missing) : missing;
            const int loan = work + buffer;
            return loan <= slots - (extended ? 896 : 1024) ? loan : 0;
        };
        auto result = m5_prefill_fit(rows, qmax, 128, shrink, may_extend, probe);
        assert(equal(result, exhaustive(rows, qmax, shrink, may_extend, probe)));
        if (result.loan) assert(result.loan == probe(result.config, result.q, result.extended));
        ++checks;
    }
    // Deliberate 32k case: a bounded 32-expert bank fits; 64/full would
    // force another pass. At short length, even reduced Q untiled precedes
    // tiled, preserving existing short-prompt operation order.
    const auto small_bank = [](const M5PrefillConfig &c, int q, bool extended) {
        return c.page_tasks && c.bank == 32 && extended && q <= 2816 ? 868 : 0;
    };
    const auto long_plan = m5_prefill_fit(32368, 4096, 128, true, true, small_bank);
    assert(long_plan.loan == 868 && long_plan.q == 2816 && long_plan.config.bank == 32 && long_plan.extended);
    const auto short_probe = [](const M5PrefillConfig &c, int q, bool extended) {
        return !c.page_tasks && extended && q <= 2048 ? 600 : c.page_tasks ? 500 : 0;
    };
    const auto short_plan = m5_prefill_fit(8192, 4096, 128, true, true, short_probe);
    assert(short_plan.loan == 600 && short_plan.q == 2048 && !short_plan.config.page_tasks && short_plan.extended);
    const auto wider = [](const M5PrefillConfig &c, int q, bool extended) {
        return c.bank == 32 && (extended || q <= 2048) ? (extended ? 860 : 750) : 0;
    };
    const auto wide_plan = m5_prefill_fit(28672, 4096, 128, true, true, wider);
    assert(wide_plan.q == 4096 && wide_plan.extended);
    const auto tied_plan = m5_prefill_fit(28672, 2048, 128, true, true, wider);
    assert(tied_plan.q == 2048 && !tied_plan.extended);
    assert(!m5_prefill_fit(32368, 4096, 128, false, true, small_bank).loan);
    assert(!m5_prefill_fit(32368, 4096, 128, true, false, small_bank).loan);
    const auto rescue_probe = [](const M5PrefillConfig &c, int q, bool extended) {
        assert(c.page_tasks == 384 && c.dense_rows == 16384 && c.attention_rows == 4096 && c.mtp_rows == 4096 && c.bank == 32);
        if (!extended) return 0;
        return q <= 2048 ? 864 : q <= 2176 ? 870 : 0;
    };
    const auto rescue = m5_prefill_rescue(32368, 4096, 128, true, 745, 873, rescue_probe);
    assert(rescue.q == 2048 && rescue.loan == 864 && rescue.extended);
    assert(!m5_prefill_rescue(8192, 4096, 128, true, 745, 873, rescue_probe).loan);
    assert(!m5_prefill_rescue(32368, 4096, 128, true, 745, 868, rescue_probe).loan);
    assert(!m5_prefill_rescue(32368, 4096, 128, true, 745, 0, rescue_probe).loan);
    assert(!m5_prefill_rescue(32368, 2176, 128, false, 745, 873, rescue_probe).loan);
    assert(m5_prefill_rescue(32368, 2048, 128, false, 745, 873, rescue_probe).loan == 864);
    const auto tie = [](const M5PrefillConfig &, int q, bool) { return q <= 2048 ? 700 : 0; };
    assert(!m5_prefill_rescue(32368, 4096, 128, true, 745, 873, tie).extended);
    const M5PrefillPlan full{{}, 4096, 1688, false};
    const auto same_work = [](int q) -> std::size_t { assert(q == 7168); return 3766689792ull; };
    const auto bigger_work = [](int) -> std::size_t { return 3766689793ull; };
    const auto no_probe = [](int) -> std::size_t { assert(false); return 0; };
    assert(m5_prefill_qwide(32368, 32368, 5307, false, full, 3766689792ull, same_work) == 7168);
    assert(m5_prefill_qwide(28672, 28672, 5104, false, full, 3766689792ull, same_work) == 7168);
    assert(m5_prefill_qwide(32368, 32368, 5307, false, full, 3766689792ull, bigger_work) == 4096);
    assert(m5_prefill_qwide(28664, 28664, 5307, false, full, 3766689792ull, no_probe) == 4096);
    assert(m5_prefill_qwide(8192, 32368, 5307, false, full, 3766689792ull, no_probe) == 4096);
    assert(m5_prefill_qwide(28672, 32368, 5307, false, full, 3766689792ull, no_probe) == 4096);
    assert(m5_prefill_qwide(32368, 32368, 5103, false, full, 3766689792ull, no_probe) == 4096);
    assert(m5_prefill_qwide(32368, 32368, 5307, true, full, 3766689792ull, no_probe) == 4096);
    auto ineligible = full; ineligible.config.bank = 32;
    assert(m5_prefill_qwide(32368, 32368, 5307, false, ineligible, 3766689792ull, no_probe) == 4096);
    ineligible = full; ineligible.config.page_tasks = 512;
    assert(m5_prefill_qwide(32368, 32368, 5307, false, ineligible, 3766689792ull, no_probe) == 4096);
    ineligible = full; ineligible.extended = true;
    assert(m5_prefill_qwide(32368, 32368, 5307, false, ineligible, 3766689792ull, no_probe) == 4096);
    std::printf("PASS %d exhaustive monotone plans and directed rescue/full-budget qwide checks\n", checks);
}
