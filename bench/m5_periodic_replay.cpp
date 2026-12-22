// CPU replay only. Read a comma-separated prompt followed by generated IDs.
// Advance by the accepted prefix and one target token, never inspect future IDs
// while proposing. This estimates rounds, not GPU speed or exact MTP behavior.
#include "../engine/tok.h"
#include "../engine/copy_draft.cuh"
#include "../engine/periodic_draft.h"
#include <fstream>
#include <iostream>
#include <sstream>
#include <iterator>

int main(int argc, char **argv) {
    if (argc != 4) {
        std::cerr << "usage: replay tok.bin full.ids prompt_count | replay tok.bin --text[8] reply.txt\n";
        return 2;
    }
    Tok tok;
    if (!tok.load(argv[1])) return 2;
    std::vector<int> ids;
    int prompt = 0;
    const bool index8 = std::string(argv[2]) == "--text8";
    if (index8 || std::string(argv[2]) == "--text") {
        // Compare tokenizers on identical text. No request prefix is available.
        std::ifstream f(argv[3], std::ios::binary);
        if (!f) return 2;
        const std::string text(std::istreambuf_iterator<char>(f), {});
        ids = tok.encode(text, false);
        if (ids.empty() || tok.decode(ids, false) != text) return 2;
        std::cout << "tokens=" << ids.size() << '\n';
    } else {
        std::ifstream f(argv[2]);
        std::string s;
        while (std::getline(f, s, ',')) {
            std::istringstream part(s);
            int id;
            if (!(part >> id) || id < 0 || id >= tok.n_ids() || !(part >> std::ws).eof()) return 2;
            ids.push_back(id);
        }
        std::istringstream count(argv[3]);
        if (!(count >> prompt) || !(count >> std::ws).eof() || prompt <= 0 || prompt >= (int)ids.size()) return 2;
    }
    PeriodicProposal model(tok);
    for (int width : {4, 8, 16, 32}) for (bool periodic : {false, true}) {
        CopyDraft copy;
        copy.MIN = index8 ? CopyDraft::DEFAULT_MIN : 3;
        std::vector<int> prefix(ids.begin(), ids.begin()+prompt);
        int rounds = 0, hits = 0, attempts = 0, triggered = 0;
        while (prefix.size() < ids.size()) {
            int guesses[31], len = 0;
            int n = periodic ? model.propose(prefix, width-1, guesses) : 0;
            if (n) ++triggered;
            else n = copy.propose([&](int i){ return prefix[i]; }, (int)prefix.size(), width-1, guesses, len);
            ++rounds;
            attempts += n;
            int kept = 0;
            while (kept < n && prefix.size() < ids.size() && ids[prefix.size()] == guesses[kept]) {
                prefix.push_back(guesses[kept++]);
                ++hits;
            }
            if (prefix.size() < ids.size()) prefix.push_back(ids[prefix.size()]);
        }
        if (prefix != ids) return 1;
        std::cout << "width=" << width << " periodic=" << periodic << " rounds=" << rounds
                  << " triggered=" << triggered << " hits=" << hits << " proposed=" << attempts << '\n';
    }
}
