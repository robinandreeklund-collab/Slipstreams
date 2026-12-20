// engine/copy_draft.cuh - the copy beside the drafter: a second block of guesses that needs no weights.
//
// Where the last MIN or more tokens of the conversation stood earlier in it, what followed them there is proposed as
// the next tokens: a tool's name and arguments, a quotation, code or data that repeats itself. Every position is known
// by a hash of the MIN tokens that end there; of up to TRY earlier positions with the same hash the longest match (at
// most LONG tokens) is taken, the latest of the longest. The proposal is checked by the trunk like any draft, so the
// text is the same with it and without it.
//
// The same logic as Copy4 in engine/serve_q4.cu (the Qwen4 server), written once here for the Mistral engine. When the
// Mistral work reaches main, serve_q4.cu is to take this file in place of its own copy, its fixed checks showing that
// nothing changed. Which block a round verifies (this one or the drafter's) is decided outside, by the expected tokens
// a millisecond of each window.
#pragma once

#include <algorithm>
#include <vector>

struct CopyDraft {
    static constexpr int BITS = 16, TRY = 64, LONG = 64;
    int MIN = 8;                                             // the shortest match (Copy4's 8; set before the first index)
    std::vector<int> head, prev; int n = 0;
    template <class At> unsigned key(At &&at, int i) const {
        unsigned h = 0;
        for (int k = 0; k < MIN; ++k) h = (h ^ (unsigned)at(i - k)) * 0x9E3779B1u, h ^= h >> 15;
        return h >> (32 - BITS);
    }
    void reset() { head.clear(); prev.clear(); n = 0; }
    // every position before `to` is known by the MIN tokens that end there
    template <class At> void index(At &&at, int to) {
        if (head.empty()) head.assign((size_t)1 << BITS, -1);
        if ((int)prev.size() < to) prev.resize(std::max((size_t)to, prev.size() * 2), -1);
        for (; n < to; ++n) if (n >= MIN - 1) { const unsigned h = key(at, n); prev[n] = head[h]; head[h] = n; }
    }
    // where the longest earlier match of the last tokens of a context of L ends, the latest of them; -1: none
    template <class At> int find(At &&at, int L, int &len) {
        len = 0; int best = -1; if (L < MIN + 1) return -1;
        index(at, L - 1);
        int j = head[key(at, L - 1)];
        for (int c = 0; j >= 0 && c < TRY && len < LONG; ++c, j = prev[j]) {
            int l = 0; while (l < LONG && j - l >= 0 && at(j - l) == at(L - 1 - l)) ++l;
            if (l > len) { len = l; best = j; }
        }
        return best;
    }
    // up to k tokens that followed the match, only those already in the context; how many were written to out
    template <class At> int propose(At &&at, int L, int k, int *out, int &len) {
        const int e = find(at, L, len); if (e < 0) return 0;
        int m = 0; while (m < k && e + 1 + m < L) { out[m] = at(e + 1 + m); ++m; }
        return m;
    }
};
