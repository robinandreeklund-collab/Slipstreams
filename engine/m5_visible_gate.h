#pragma once

namespace m5 {
// Per-answer policy. The first visible frame can land inside a verification
// window. Start with the next complete round and count each round only once.
struct VisibleDraftGate {
    long long boundary = -1, observed = -1, extended = 0;
    int samples = 0, first = 0, second = 0;
    bool use_two = false;

    void observe(long long round, int drafts, int kept, bool copied, bool paused) {
        if (round == observed) return;
        observed = round;
        if (boundary < 0) {
            boundary = round;
            return;
        }
        if (copied || drafts == 0 || paused) {
            samples = first = second = 0;
            use_two = false;
            return;
        }
        // kept includes the anchor. Only positions before the first
        // rejection count as accepted proposals.
        extended += drafts == 2;
        first += kept >= 2;
        second += kept >= 3;
        if (++samples == 16) {
            // Require 15 first hits to enter. To stay at width three,
            // also require at least 43 tokens over 16 rounds.
            use_two = first >= 15 && (!use_two || first + second >= 27);
            samples = first = second = 0;
        }
    }
};
} // namespace m5
