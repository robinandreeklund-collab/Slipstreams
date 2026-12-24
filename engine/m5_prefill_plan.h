#pragma once

#include <algorithm>
#include <cstddef>

// A bank capacity of zero chooses the full, single staging buffer. Bounded
// configurations use two banks and both W1/W2 planes. Tiles only affect the
// scratch layout; every successful plan still reads the whole piece once.
struct M5PrefillConfig {
    int page_tasks = 0, dense_rows = 0, attention_rows = 0, mtp_rows = 0;
    int bank = 0;
};

struct M5PrefillPlan {
    M5PrefillConfig config;
    int q = 0, loan = 0;
    bool extended = false;
};

// Probe is the engine's exact layout and loan_for for this config, Q and
// floor. Its return is the number of lendable slots (zero on failure).
// Prefer a full buffer at the same Q, then larger banks. Short reads retain
// untiled launches and normal reserve whenever they fit in one pass. Long
// reads can use moderate tiles and the extended loan for a wider Q; the
// normal reserve wins at identical Q.
template<class Probe>
M5PrefillPlan m5_prefill_fit(int rows, int qmax, int tile, bool shrink, bool may_extend, Probe probe) {
    if (rows < 8 || tile <= 0 || qmax < tile || qmax % tile) return {};
    const int qmin = shrink ? std::min(qmax, 2 * tile) : qmax;
    const M5PrefillConfig profiles[] = {{}, {512, 16384, 4096, 4096, 0}};
    const int banks[] = {0, 64, 32};
    const auto fit = [&](int first, int end, bool extended) {
        M5PrefillPlan best;
        // Try the requested width before doing any binary searches.
        for (int p = first; p < end; ++p) for (int bank : banks) {
            M5PrefillConfig config = profiles[p]; config.bank = bank;
            const int n = probe(config, qmax, extended);
            if (n) return M5PrefillPlan{config, qmax, n, extended};
        }
        if (!shrink) return best;
        for (int p = first; p < end; ++p) for (int bank : banks) {
            M5PrefillConfig config = profiles[p]; config.bank = bank;
            // Scratch size is monotone in Q. Identical Q retains the first,
            // untiled/full/larger-bank preference from the loop order.
            int low = std::max(qmin, best.q + tile) / tile, high = qmax / tile - 1;
            while (low <= high) {
                const int mid = low + (high - low) / 2, q = mid * tile;
                const int n = probe(config, q, extended);
                if (n) { best = {config, q, n, extended}; low = mid + 1; }
                else high = mid - 1;
            }
        }
        return best;
    };
    const int floors = may_extend ? 2 : 1;
    if (rows <= 8192) {
        for (int p = 0; p < 2; ++p) for (int floor = 0; floor < floors; ++floor) {
            auto plan = fit(p, p + 1, floor != 0);
            if (plan.loan) return plan;
        }
    } else {
        auto normal = fit(0, 2, false);
        if (!may_extend || normal.q == qmax) return normal;
        auto extended = fit(0, 2, true);
        return extended.q > normal.q ? extended : normal;
    }
    return {};
}

// Last one-pass attempt for compact row2 storage. Keep the 32-expert
// banks and the usual resident floor; reduce only the expert page area.
// A further five lendable slots remain free for this optional plan.
template<class Probe>
M5PrefillPlan m5_prefill_rescue(int rows, int qmax, int tile, bool shrink,
                              int normal_available, int extended_available, Probe probe) {
    if (rows <= 8192 || tile <= 0 || qmax < tile || qmax % tile) return {};
    const int qmin = shrink ? std::min(qmax, 2 * tile) : qmax;
    const M5PrefillConfig config{384, 16384, 4096, 4096, 32};
    for (int q = qmax; q >= qmin; q -= tile) {
        for (int floor = 0; floor < 2; ++floor) {
            const int available = floor ? extended_available : normal_available;
            if (available < 6) continue;
            const int loan = probe(config, q, floor != 0);
            if (loan && loan <= available - 5) return {config, q, loan, floor != 0};
        }
    }
    return {};
}

// Widen the GDP projection only for the measured long, fresh full-budget
// shape. The selected base plan, expert staging and resident reserve stay
// unchanged. The caller must restore its layout if the extra width fails.
template<class Layout>
int m5_prefill_qwide(int rows, int context, int slots, bool fixed_width,
                     const M5PrefillPlan &plan, std::size_t work, Layout layout) {
    const auto &c = plan.config;
    if (fixed_width || rows != context || rows < 28672 || slots < 5104 || !plan.loan ||
        plan.q != 4096 || plan.extended || c.bank || c.page_tasks || c.dense_rows || c.attention_rows || c.mtp_rows)
        return plan.q;
    return layout(7168) == work ? 7168 : plan.q;
}
