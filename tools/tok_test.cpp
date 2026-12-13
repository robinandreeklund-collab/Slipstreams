// Test driver for engine/tok.h: tok_test <tok.bin> <in> <out> [plain]. plain: control tokens are not matched. in: u32 count, then (u32 length, bytes) per string.
// out: per string u32 count and the ids.
#include "../engine/tok.h"
int main(int argc, char **argv) {
    if (argc < 4) return 2;
    const bool special = !(argc > 4 && !strcmp(argv[4], "plain"));
    Tok t; if (!t.load(argv[1])) { fprintf(stderr, "cannot load %s\n", argv[1]); return 1; }
    FILE *f = fopen(argv[2], "rb"), *o = fopen(argv[3], "wb"); if (!f || !o) return 1;
    uint32_t n; fread(&n, 4, 1, f);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t len; fread(&len, 4, 1, f); std::string s(len, 0); if (len) fread(&s[0], 1, len, f);
        const std::vector<int> ids = t.encode(s, special);
        const uint32_t c = (uint32_t)ids.size(); fwrite(&c, 4, 1, o); if (c) fwrite(ids.data(), 4, c, o);
    }
    fclose(f); fclose(o); return 0;
}
