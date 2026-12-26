// The token path's logits for the first positions of a text, as float32, to set two builds of it beside each other (the sums
// by a tree, and m5_prompt_token_chain.cu: in a chain).   m5_prompt_token.exe <packed dir> <file of ids> <positions> <out>
#define M5_NO_MAIN
#include "m5.cu"
int main(int argc, char **argv) {
    using namespace m5; if (argc < 5) return 1; std::vector<int> ids; { std::ifstream f(argv[2]); std::string s((std::istreambuf_iterator<char>(f)), {}); for (char *p = strtok(&s[0], ", \r\n\t"); p; p = strtok(nullptr, ", \r\n\t")) ids.push_back(atoi(p)); }
    const int n = std::min(atoi(argv[3]), (int)ids.size()); static Engine e; e.lock_experts = e.map_experts = e.card_experts = e.side_on = e.side_pick = true; CK(cudaSetDeviceFlags(cudaDeviceMapHost)); e.load(argv[1], "", false); e.setup(n + 64);
    FILE *f = fopen(argv[4], "wb"); if (!f) return 1; for (int p = 0; p < n; ++p) { e.step(ids[p], true); CK(cudaStreamSynchronize(e.sm)); if (fwrite(e.hlogits, 4, nV, f) != (size_t)nV) return 1; } return fclose(f) ? 1 : 0;
}
