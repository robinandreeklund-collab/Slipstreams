// A periodic predictor can remain confident for a while after the answer
// leaves a repeated structure. Recover by probing the existing narrow width.
#pragma once
#include <algorithm>

struct PeriodicBrake {
    int strikes = 0, retry_position = 0, delay = 8;
    bool cautious = false;
    int strike_limit = 2;
    long long downshifted = 0, withheld = 0, recovered = 0;

    int width(int ordinary, int position) {
        if (position < retry_position) { ++withheld; return 0; }
        if (cautious && ordinary > 4) return 4;
        return ordinary;
    }

    void observe(int width, int position, int kept, int ordinary) {
        if (width > 4) {
            // Two consecutive costly rounds suggest a change of structure.
            // A single short prefix can also be a field exception in a table.
            if (kept <= width / 4) {
                if (++strikes >= strike_limit) cautious = true;
            } else strikes = 0;
            return;
        }
        // The ordinary width-four policy is unchanged. The narrow outcomes
        // only govern re-entry after a wide failure.
        if (!cautious) return;
        downshifted += ordinary > 4;
        if (kept >= 3) {
            recovered += cautious;
            strikes = 0; cautious = false; delay = 8;
        } else if (kept == 1) {
            cautious = true;
            retry_position = position + kept + delay;
            delay = std::min(delay * 2, 32);
        }
    }
};
