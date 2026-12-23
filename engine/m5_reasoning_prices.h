// Actual recent verification costs for long reasoning prefixes. The ordinary
// forced probes still run and supply prices until there is enough evidence.
#pragma once

namespace m5 {
struct ReasoningPrices {
    static constexpr int history = 16, minimum = 8, start = 128;
    struct Window {
        double samples[history] = {}, sum = 0;
        int count = 0, next = 0;
        void add(double elapsed) {
            sum += elapsed - samples[next];
            samples[next] = elapsed;
            next = (next + 1) % history;
            if (count < history) ++count;
        }
        double price(double fallback, long long words) const {
            return words >= start && count >= minimum ? sum / count : fallback;
        }
    } windows[2];
    long long eligible = 0, guard_checks = 0, original_only = 0, recent_only = 0, pause_triggers = 0;

    // Count disagreements on the same completed guard window, without
    // claiming these would be the actual pauses in another round schedule.
    void observe_guard(double rate, double original, long long words, bool triggered) {
        if (triggered) ++pause_triggers;
        if (words < start || windows[0].count < minimum) return;
        ++guard_checks;
        const bool old_pause = rate < .9 / original;
        const bool new_pause = rate < .9 / price(1, original, words);
        original_only += old_pause && !new_pause;
        recent_only += new_pause && !old_pause;
    }

    void observe(int width, double elapsed) {
        if ((width == 1 || width == 2) && elapsed > 0) windows[width - 1].add(elapsed);
    }
    double price(int width, double fallback, long long words) const {
        return width == 1 || width == 2 ? windows[width - 1].price(fallback, words) : fallback;
    }
    bool active(long long words) const {
        return words >= start && (windows[0].count >= minimum || windows[1].count >= minimum);
    }
};
} // namespace m5
