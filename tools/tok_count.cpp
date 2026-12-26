// Counts token ids over texts with the engine's own tokenizer (engine/tok.h): tok_count <tok.bin> <texts> <out>.
// <texts>: texts separated by a zero byte. Writes int64 counts, one an id. Message data is encoded as the chat
// protocol encodes it: without matching control tokens.
#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>
#include "../engine/tok.h"

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "tok_count <tok.bin> <texts> <out>\n"); return 1; }
    Tok tok; if (!tok.load(argv[1])) { fprintf(stderr, "cannot load %s\n", argv[1]); return 1; }
    FILE *f = fopen(argv[2], "rb"); if (!f) return 1;
    std::string all; char buf[1 << 16]; size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) all.append(buf, n);
    fclose(f);
    std::vector<long long> cnt(1 << 20, 0); size_t from = 0, texts = 0, total = 0; int maxid = 0;
    while (from < all.size()) {
        size_t to = all.find('\0', from); if (to == std::string::npos) to = all.size();
        for (int id : tok.encode(all.substr(from, to - from), false)) { if (id >= 0 && id < (int)cnt.size()) { ++cnt[id]; if (id > maxid) maxid = id; } ++total; }
        ++texts; from = to + 1;
    }
    FILE *o = fopen(argv[3], "wb"); fwrite(cnt.data(), sizeof(long long), (size_t)maxid + 1, o); fclose(o);
    printf("%zu texts, %zu tokens, ids up to %d\n", texts, total, maxid);
}
