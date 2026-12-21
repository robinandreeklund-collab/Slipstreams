// The long read's loan beside the Mistral branch's place table: the clock's hand and reference bits (PlaceTab.hand, .ref), and
// the drafter's experts, which share the places when it is loaded (Engine::eblocks). Lends the last places (the drafter's
// among them), checks the hand stays under etot, the lent places' bits are clear, the drafter's lent experts are listed and
// have no place, nothing names a lent place; gives them back and checks every table is as before, on the host and the card.
//   m5_prompt_lendcheck.exe <packed dir>
// Build as m5_prompt_pass.cu.
#define M5_NO_MAIN
#include <cuda_fp8.h>
#include <functional>
#include "m5.cu"
namespace m5 {
#include "m5_prompt.cuh"
#include "m5_prompt_prod.cuh"
#include "m5_prompt_rest.cuh"
#include "m5_prompt_route.cuh"
#include "m5_prompt_attn.cuh"
#include "m5_prompt_lend.cuh"
#include "m5_prompt_pass.cuh"
}
int main(int argc, char **argv) {
    using namespace m5;
    if (argc < 2) { fprintf(stderr, "m5_prompt_lendcheck <packed dir>\n"); return 1; }
    static Engine e; e.lock_experts = e.map_experts = e.card_experts = e.side_on = e.side_pick = true; e.mtp_on = true;
    CK(cudaSetDeviceFlags(cudaDeviceMapHost)); e.load(argv[1], "", false); e.setup(4096 + 64);
    if (!e.mtp_loaded) die("the drafter is not loaded");
    printf("drafter's expert layer %d of %zu; places %d, %d a layer\n", e.mb.layer, e.layers.size(), e.etot, e.ecap);
    e.places_side(false); for (int x = 0; x < mE; ++x) for (const Block &B : e.blocks) if (B.ffn == 2 && x < e.ecap) (void)e.expert_place(B.layer, x);
    for (int x = 0; x < mE && x < e.ecap; ++x) (void)e.expert_place(e.mb.layer, x);   // the drafter's last: the last places
    e.places_side(true); e.places_side(false);
    const auto eplace0 = e.eplace; const auto ol0 = e.eowner_l, oe0 = e.eowner_e; const auto us0 = e.eused; const int etot0 = e.etot;
    int mtp_last = 0; for (int i = etot0 - e.ecap; i < etot0; ++i) mtp_last += e.eowner_l[i] == e.mb.layer;
    printf("the drafter's experts in the last %d places: %d\n", e.ecap, mtp_last);
    { const uint32_t h = etot0 - 1; CK(cudaMemcpy(e.pt.hand, &h, 4, cudaMemcpyHostToDevice)); CK(cudaMemset(e.pt.ref, 1, etot0)); }
    bool ok = mtp_last > 0; Loan l; const int n = e.ecap;
    if (!lend(e, n, l)) die("lend refused");
    uint32_t h; CK(cudaMemcpy(&h, e.pt.hand, 4, cudaMemcpyDeviceToHost)); std::vector<uint8_t> ref(etot0); CK(cudaMemcpy(ref.data(), e.pt.ref, etot0, cudaMemcpyDeviceToHost));
    int refset = 0; for (int i = e.etot; i < etot0; ++i) refset += ref[i] != 0;
    int listed = 0, placed = 0, naming = 0;
    for (int i = etot0 - n; i < etot0; ++i) if (ol0[i] == e.mb.layer) { bool in = false; for (const auto &w : l.was) in = in || (w.place == i && w.layer == e.mb.layer && w.expert == oe0[i]); listed += in; placed += e.eplace[e.mb.layer][oe0[i]] >= 0; }
    for (size_t L = 0; L < e.eplace.size(); ++L) for (int v : e.eplace[L]) naming += v >= e.etot;
    printf("lent %d: etot %d -> %d; hand %u (%s); reference bits set in the lent places %d; the drafter's lent experts listed %d of %d, still placed %d; places that name a lent one %d\n",
           n, etot0, e.etot, h, h < (uint32_t)e.etot ? "inside" : "OUTSIDE", refset, listed, mtp_last, placed, naming);
    ok = ok && h < (uint32_t)e.etot && refset == 0 && listed == mtp_last && placed == 0 && naming == 0;
    give_back(e, l); e.places_side(true); e.places_side(false);
    const bool same = e.etot == etot0 && e.eplace == eplace0 && e.eowner_l == ol0 && e.eowner_e == oe0 && e.eused == us0;
    printf("given back, after the card's tables and back: %s\n", same ? "every table as before" : "TABLES DIFFER"); ok = ok && same;
    printf(ok ? "PASSED\n" : "FAILED\n"); return ok ? 0 : 1;
}
