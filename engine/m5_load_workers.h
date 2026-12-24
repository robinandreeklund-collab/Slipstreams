#pragma once

#include <atomic>
#include <thread>
#include <vector>

// Join every started worker even if launching a later worker throws, or a
// worker fails. Callers must abandon partial results when false is returned.
template<class Work, class Launch>
inline bool m5_load_workers(unsigned workers, Work work, Launch launch) {
    if (!workers) return false;
    std::atomic<bool> failed{false};
    const auto run = [&] {
        try {
            if (!work(failed)) failed.store(true);
        } catch (...) {
            failed.store(true);
        }
    };
    std::vector<std::thread> threads;
    try {
        threads.reserve(workers);
        for (unsigned i = 0; i < workers; ++i) threads.emplace_back(launch(run));
    } catch (...) {
        failed.store(true);
    }
    for (auto &thread : threads) thread.join();
    return !failed.load();
}

template<class Work>
inline bool m5_load_workers(unsigned workers, Work work) {
    return m5_load_workers(workers, work, [](const auto &run) { return std::thread(run); });
}
