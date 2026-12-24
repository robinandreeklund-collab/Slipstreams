#include "../engine/m5_load_overlap.h"
#include "../engine/m5_load_workers.h"
#include <array>
#include <atomic>
#include <cassert>
#include <cstdio>
#include <stdexcept>
#include <thread>

int main() {
    const auto caller = std::this_thread::get_id();
    const std::vector<int> layers{0,1,2,3,4};
    for (int repeat = 0; repeat < 40; ++repeat) {
        std::array<std::array<int, 16>, 5> payload{};
        std::atomic<int> fills{0}, finished{0}, prepared{0};
        std::atomic<bool> entered{false}, second_alloc{false};
        const auto allocate = [&](int layer) {
            assert(std::this_thread::get_id() == caller);
            if (layer == 1) {
                while (!entered.load()) std::this_thread::yield();
                assert(fills == 1 && finished == 0);
                second_alloc = true;
            }
            assert(layer <= finished+1);
            payload[layer].fill(-layer-10);
            ++prepared;
            return true;
        };
        const auto fill = [&](int layer) {
            assert(std::this_thread::get_id() != caller);
            assert(++fills == 1 && prepared >= layer+1 && finished == layer);
            if (layer == 0) {
                entered = true;
                while (!second_alloc.load()) std::this_thread::yield();
            }
            std::atomic<int> next{0};
            const bool ok = m5_load_workers(8, [&](const std::atomic<bool> &failed) {
                for (int i; !failed.load() && (i=next.fetch_add(1)) < (int)payload[layer].size();) {
                    assert(payload[layer][i] == -layer-10);
                    payload[layer][i] = layer*32+i;
                }
                return true;
            });
            assert(--fills == 0);
            ++finished;
            return ok;
        };
        const auto result = m5::load_layers_overlapped(layers,allocate,fill);
        assert(result.status == m5::LayerLoadOverlap::Ready && result.layers == 5 && prepared == 5 && finished == 5);
        for (int layer : layers) for(int i=0;i<16;++i) assert(payload[layer][i]==layer*32+i);
    }
    for (bool throws : {false,true}) {
        std::atomic<bool> entered{false}, release{false}, completed{false};
        const auto failed_allocation = m5::load_layers_overlapped(layers,[&](int layer) {
            if (layer == 0) return true;
            assert(layer == 1);
            while (!entered.load()) std::this_thread::yield();
            release = true;
            if (throws) throw std::runtime_error("mock allocation failure");
            return false;
        },[&](int layer) {
            assert(layer == 0);
            entered = true;
            while (!release.load()) std::this_thread::yield();
            completed = true;
            return true;
        });
        assert(failed_allocation.status == m5::LayerLoadOverlap::AllocationFailed && failed_allocation.layers == 1 && completed);
        std::atomic<int> allocations{0}, called{0};
        const auto failed_fill = m5::load_layers_overlapped(layers,[&](int) { ++allocations; return true; },[&](int layer) {
            assert(layer == 0);
            ++called;
            if (throws) throw std::runtime_error("mock fill failure");
            return false;
        });
        assert(failed_fill.status == m5::LayerLoadOverlap::FillFailed && failed_fill.layers == 0 && allocations == 2 && called == 1);
    }
    std::puts("PASS one-layer lead, concurrent fill, exact bytes and failure draining");
}
