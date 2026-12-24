#pragma once

#include <future>
#include <vector>

namespace m5 {
struct LayerLoadOverlap {
    enum Status { Ready, AllocationFailed, FillFailed, LaunchFailed } status = Ready;
    int layers = 0;
};

// The caller alone allocates (and can use CUDA). At most one CPU fill is
// active and one later layer has been allocated. Do not return an error
// while a previous callback can still access any of the caller's storage.
template<class Allocate, class Fill>
LayerLoadOverlap load_layers_overlapped(const std::vector<int> &layers, Allocate allocate, Fill fill) {
    LayerLoadOverlap result;
    std::future<bool> pending;
    const auto join = [&] {
        if (!pending.valid()) return true;
        try {
            if (pending.get()) { ++result.layers; return true; }
        } catch (...) {
            // get() has joined even when the CPU callback throws.
        }
        return false;
    };
    for (const int layer : layers) {
        bool ready = false;
        try { ready = allocate(layer); } catch (...) {}
        const bool previous = join();
        if (!ready) { result.status = LayerLoadOverlap::AllocationFailed; return result; }
        if (!previous) { result.status = LayerLoadOverlap::FillFailed; return result; }
        try {
            pending = std::async(std::launch::async, [&, layer] { return fill(layer); });
        } catch (...) {
            result.status = LayerLoadOverlap::LaunchFailed;
            return result;
        }
    }
    if (!join()) result.status = LayerLoadOverlap::FillFailed;
    return result;
}
} // namespace m5
