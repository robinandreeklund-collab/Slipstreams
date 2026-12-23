#pragma once

#include <vector>

struct M5ExpertRange {
    int first, end, tasks, missing;
};

struct M5ExpertPage {
    int task, tasks, row;
};

// The ordinary selective path has one bank. Ping-pong applies only to
// bounded expert groups, reserving two disjoint banks of the same size.
inline int m5_expert_buffer_banks(bool single, int batch_limit, bool pingpong) {
    return single && !(batch_limit && pingpong) ? 1 : 2;
}

// Host submission credits: group k uses bank k % banks. A bank may be
// queued again only after the previous group's use-event has been recorded.
// CUDA waits on that event before actually overwriting the bank.
struct M5ExpertBankQueue {
    int queued = 0, consumed = 0;
    void reset() { queued = consumed = 0; }
    int enqueue(int count, int banks) {
        if (queued >= count || queued - consumed >= banks) return -1;
        return queued++;
    }
    int finish() { return consumed < queued ? consumed++ : -1; }
};

// Whole product tasks are in ascending expert and row order. A page's
// actual rows are contiguous even when an expert's last task is partial.
// Rebase its task offsets to row and retain the original global yx/pos.
inline std::vector<M5ExpertPage> m5_expert_pages(const int *counts, int experts, int tile, int limit, int first, int end) {
    std::vector<M5ExpertPage> pages;
    if (!counts || experts <= 0 || tile <= 0 || limit <= 0 || first < 0 || first > end || end > experts) return pages;
    int row = 0, task = 0;
    for (int e = 0; e < end; ++e) {
        const int n = counts[e];
        if (n < 0) return {};
        if (e >= first) for (int a = 0; a < n; a += tile, ++task) {
            if (task % limit == 0) pages.push_back({task, 0, row + a});
            ++pages.back().tasks;
        }
        row += n;
    }
    return pages;
}

// A buffer at the lower end of the same subpass-count plateau lends fewer
// resident expert places. The auto policy bounds the worst layer to four
// subpasses, as in the validated 128-of-512 configuration.
inline int m5_auto_expert_buffer(int top, int max_buffer, int max_subpasses = 4) {
    if (top <= 0 || max_buffer <= 0) return 0;
    const int subpasses = (top + max_buffer - 1) / max_buffer;
    if (subpasses > max_subpasses) return 0;
    return (top + subpasses - 1) / subpasses;
}

// Ranges preserve the experts' order and never introduce additional expert
// demand. All resident experts in a range can run alongside its at most
// limit selected nonresident experts. The tile count excludes empty tasks.
template<class Resident>
std::vector<M5ExpertRange> m5_expert_ranges(const int *counts, int experts, int tile, int limit, Resident resident) {
    std::vector<M5ExpertRange> ranges;
    if (!counts || experts <= 0 || tile <= 0 || limit <= 0) return ranges;
    int first = 0, tasks = 0, missing = 0;
    for (int e = 0; e < experts; ++e) {
        const int n = counts[e];
        if (n < 0) return {};
        if (!n) continue;
        const bool fetch = !resident(e);
        if (fetch && missing == limit) {
            ranges.push_back({first, e, tasks, missing});
            first = e; tasks = 0; missing = 0;
        }
        tasks += (n + tile - 1) / tile;
        missing += fetch;
    }
    if (tasks) ranges.push_back({first, experts, tasks, missing});
    return ranges;
}
