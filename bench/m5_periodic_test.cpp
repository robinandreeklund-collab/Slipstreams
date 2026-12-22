// Standalone C++17 CPU checks for periodic proposals.
#include "../engine/periodic_draft.h"
#include <cassert>

struct TokenizerStub {
    int n_ids() const { return 1200; }
    bool is_special(int id) const { return id == 1199; }
    void bytes(int id, std::string &out) const {
        if (id < 1000) out = std::to_string(id);
        else if (id == 1199) out = "4";
        else if (id == 1198) out = "04";
        else out = "field";
    }
};

int main() {
    PeriodicProposal draft(TokenizerStub{});
    std::vector<int> prefix;
    int out[32] = {};
    assert(draft.propose(prefix, 3, out) == 0);
    for (int i = 1; i <= 3; ++i) {
        prefix.insert(prefix.end(), {i, 1001, 1002, 1003, 1004, 1005, 1006, 1007});
        if (i < 3) assert(draft.propose(prefix, 3, out) == 0);
    }
    assert(draft.propose(prefix, 3, out) == 3);
    assert(out[0] == 4 && out[1] == 1001 && out[2] == 1002);
    assert(draft.propose(prefix, 31, out) == 8);
    prefix[0] = 997;
    prefix[8] = 998;
    prefix[16] = 999;
    assert(draft.propose(prefix, 1, out) == 1 && out[0] == 999);
    prefix.clear();
    for (int i = 0; i < 8; ++i)
        prefix.insert(prefix.end(), {1010+i%4, 1001, 1002, 1003, 1004, 1005, 1006, 1007});
    assert(draft.propose(prefix, 1, out) == 1 && out[0] == 1010);
    prefix.clear();
    for (int i = 0; i < 400; ++i) prefix.push_back(i);
    assert(draft.propose(prefix, 3, out) == 0);
}
