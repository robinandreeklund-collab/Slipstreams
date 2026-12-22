// A proposal only. The target model must verify every token before use.
#pragma once
#include <algorithm>
#include <array>
#include <string>
#include <vector>

struct PeriodicProposal {
    std::array<int, 1000> token;
    std::vector<int> number;

    template<class Tokenizer>
    explicit PeriodicProposal(const Tokenizer &tok) : number(tok.n_ids(), -1) {
        token.fill(-1);
        for (int i = 0; i < tok.n_ids(); ++i) {
            if (tok.is_special(i)) continue;
            std::string s;
            tok.bytes(i, s);
            if (s.empty() || s.size() > 3 || (s.size() > 1 && s.front() == '0') ||
                s.find_first_not_of("0123456789") != std::string::npos) continue;
            int n = std::stoi(s);
            token[n] = i;
            number[i] = n;
        }
    }

    // Find three consecutive similar rows, allowing fields to change.
    static int period(const std::vector<int> &x) {
        const int n = (int)x.size();
        for (int p = 8; p <= 128 && 3*p <= n; ++p) {
            int misses = 0;
            const int limit = p / 4;
            int t = n - 1;
            for (; t >= n-p; --t)
                if ((x[t] != x[t-p] || x[t] != x[t-2*p]) && ++misses > limit) break;
            if (t < n-p) return p;
        }
        return 0;
    }

    int propose(const std::vector<int> &x, int k, int *out) const {
        const int p = period(x);
        if (!p) return 0;
        const int n = (int)x.size();
        const int count = std::min(p, k);
        for (int j = 0; j < count; ++j) {
            const int i = n - p + j;
            out[j] = x[i];
            if (x[i] == x[i-p] && x[i] == x[i-2*p]) continue;
            if ((unsigned)x[i] >= number.size() || (unsigned)x[i-p] >= number.size() ||
                (unsigned)x[i-2*p] >= number.size()) return 0;
            const int a = number[x[i]], b = number[x[i-p]], c = number[x[i-2*p]];
            const int next = 2*a-b;
            if (a >= 0 && b >= 0 && c >= 0 && a-b == b-c && next >= 0 && next < (int)token.size() && token[next] >= 0) {
                out[j] = token[next];
                continue;
            }
            for (int cycle = 2; cycle <= 8 && i >= (2*cycle-1)*p; ++cycle) {
                int r = 0;
                while (r < cycle && x[i-r*p] == x[i-(r+cycle)*p]) ++r;
                if (r == cycle) { out[j] = x[i-(cycle-1)*p]; break; }
            }
        }
        return count;
    }
};
