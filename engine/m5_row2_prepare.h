#pragma once
#include "m5_scale_row2.h"
#include <atomic>
#include <thread>
#include <vector>

// One read-only scale tensor, enumerated in original expert/plane order.
// Each worker owns a distinct task's count. Prefix indices are assigned
// only after all workers join, independently of completion order.
struct M5Row2CountTask {
    const uint8_t *native;
    int rows, words;
    std::size_t first = 0, count = 0;
};

template<class Release>
inline bool m5_row2_count_tasks(std::vector<M5Row2CountTask> &tasks, unsigned workers,
                                std::size_t &total, Release release) {
    if (tasks.empty() || workers == 0 || workers > 8) return false;
    workers = (unsigned)std::min<std::size_t>(workers, tasks.size());
    std::atomic<std::size_t> next{0};
    std::atomic<bool> failed{false};
    const auto work = [&] {
        try {
            for (std::size_t i; !failed.load() && (i = next.fetch_add(1)) < tasks.size();) {
                M5Row2CountTask &task = tasks[i];
                if (!m5_row2_count(task.native, task.rows, task.words, task.count)) {
                    failed.store(true);
                    return;
                }
                release(task.native, (std::size_t)task.rows * task.words * 4);
            }
        } catch (...) {
            failed.store(true);
        }
    };
    std::vector<std::thread> threads;
    try {
        threads.reserve(workers);
        for (unsigned i = 0; i < workers; ++i) threads.emplace_back(work);
    } catch (...) {
        failed.store(true);
    }
    for (auto &t : threads) t.join();
    if (failed.load()) return false;
    std::size_t count = 0;
    // Refuse the overflow before assigning any prefix to a task.
    for (const auto &task : tasks) {
        if (task.count > M5_ROW2_MAX_EXCEPTIONS - count) return false;
        count += task.count;
    }
    std::size_t first = 0;
    for (auto &task : tasks) {
        task.first = first;
        first += task.count;
    }
    total = count;
    return true;
}
