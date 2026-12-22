#include "../engine/m5_visible_gate.h"
#include <cassert>

int main() {
    m5::VisibleDraftGate gate;
    gate.observe(10, 1, 2, false, false);
    assert(gate.boundary == 10 && gate.samples == 0);
    for (int i = 11; i <= 26; ++i) {
        gate.observe(i, 1, i <= 12 ? 1 : 2, false, false);
        gate.observe(i, 1, 2, false, false);
    }
    assert(!gate.use_two && gate.samples == 0);
    for (int i = 27; i <= 42; ++i) gate.observe(i, 1, i == 27 ? 1 : 2, false, false);
    assert(gate.use_two);
    for (int i = 43; i <= 58; ++i) gate.observe(i, 2, i < 54 ? 3 : 2, false, false);
    assert(gate.use_two && gate.extended == 16);
    for (int i = 59; i <= 74; ++i) gate.observe(i, 2, i < 69 ? 3 : 2, false, false);
    assert(!gate.use_two && gate.extended == 32);
    for (int i = 75; i <= 89; ++i) gate.observe(i, 1, 2, false, false);
    gate.observe(90, 3, 4, true, false);
    assert(!gate.use_two && gate.samples == 0);
    gate.observe(91, 1, 2, false, false);
    gate.observe(92, 0, 1, false, false);
    assert(gate.samples == 0);
    gate.observe(93, 1, 2, false, true);
    assert(!gate.use_two && gate.samples == 0);
    m5::VisibleDraftGate fresh;
    fresh.observe(0, 0, 0, false, false);
    assert(fresh.boundary == 0 && !fresh.use_two && fresh.extended == 0);
}
