// Request-local matching over complete UTF-8 fragments. Transport and channel
// boundaries belong to the caller.
#pragma once
#include "json.h"
#include <algorithm>
#include <string>
#include <utility>
#include <vector>

struct TextStop {
    static bool read(const JVal *value, std::vector<std::string> &out) {
        if (!value || value->t == JVal::Null) return true;
        const auto append = [&](const JVal &v) {
            if (v.t != JVal::Str || v.s.empty() || v.s.size() > 1024) return false;
            for (size_t i = 0; i < v.s.size();) {
                uint32_t cp;
                const size_t n = Tok::utf8_one(v.s.data(), v.s.size(), i, cp);
                if (n == 1 && (unsigned char)v.s[i] >= 0x80) return false;
                i += n;
            }
            out.push_back(v.s);
            return true;
        };
        if (value->t != JVal::Arr) return append(*value);
        if (value->a.size() > 4) return false;
        for (const JVal &v : value->a) if (!append(v)) return false;
        return true;
    }

    explicit TextStop(const std::vector<std::string> &stops) {
        for (const auto &sequence : stops) {
            Pattern pattern{sequence, std::vector<size_t>(sequence.size())};
            for (size_t i = 1, n = 0; i < sequence.size(); ++i)
                pattern.prefix[i] = n = pattern.advance(n, sequence[i]);
            patterns.push_back(std::move(pattern));
        }
    }

    // First complete match wins, with the longest match winning at the same end.
    // UTF-8 self-synchronizes, so a valid stop can only start and end at scalar boundaries.
    std::string push(const std::string &piece) {
        if (matched || piece.empty()) return {};
        const size_t start = pending.size();
        pending += piece;
        for (size_t i = start; i < pending.size(); ++i) {
            size_t longest = 0;
            for (auto &pattern : patterns) {
                pattern.length = pattern.advance(pattern.length, pending[i]);
                if (pattern.length == pattern.sequence.size()) longest = std::max(longest, pattern.length);
            }
            if (longest) {
                matched = true;
                std::string out = pending.substr(0, i + 1 - longest);
                pending.clear();
                return out;
            }
        }
        size_t held = 0;
        for (const auto &pattern : patterns) held = std::max(held, pattern.length);
        const size_t visible = pending.size() - held;
        std::string out = pending.substr(0, visible);
        pending.erase(0, visible);
        return out;
    }

    std::string boundary() {
        for (auto &pattern : patterns) pattern.length = 0;
        return std::exchange(pending, {});
    }

    bool matched = false;
    std::string raw; // unfinished raw-completion UTF-8, if needed by the caller

private:
    struct Pattern {
        std::string sequence;
        std::vector<size_t> prefix;
        size_t length = 0;

        size_t advance(size_t n, char c) const {
            while (n && c != sequence[n]) n = prefix[n - 1];
            if (c == sequence[n]) ++n;
            return n;
        }
    };
    std::vector<Pattern> patterns;
    std::string pending;
};
