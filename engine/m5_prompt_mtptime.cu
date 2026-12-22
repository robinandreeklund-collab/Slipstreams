// What the drafter's prompt costs today: Engine::mtp_step(.., experts false) as spec_read calls it, once a prompt position,
// timed at positions 2,047, 16,383, 32,767 and 65,535 (its keys there whatever they hold: the time, not the numbers).
//   m5_prompt_mtptime.exe <packed dir> [reps, 200]
// Build as m5_prompt_pass.cu.
#define M5_NO_MAIN
#include <cuda_fp8.h>
#include <functional>
#include "m5.cu"
int main(int argc, char **argv) {
    using namespace m5;
    if (argc < 2) { fprintf(stderr, "m5_prompt_mtptime <packed dir> [reps]\n"); return 1; }
    const int reps = argc > 2 ? atoi(argv[2]) : 200;
    static Engine e; e.lock_experts = e.map_experts = e.card_experts = e.side_on = e.side_pick = true; e.mtp_on = true;
    CK(cudaSetDeviceFlags(cudaDeviceMapHost)); e.load(argv[1], "", false); e.setup(65536 + 64);
    if (!e.mtp_loaded) die("the drafter is not loaded");
    e.reset(); e.forward({1, 1000, 2000, 3000}, "", false); CK(cudaDeviceSynchronize());   // hf holds a row
    const auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    for (const int pos : {2047, 16383, 32767, 65535}) {
        for (int k = 0; k < 20; ++k) e.mtp_step(e.hf, 1000 + k, pos, false, e.mout); CK(cudaDeviceSynchronize());
        double a = now(); for (int k = 0; k < reps; ++k) e.mtp_step(e.hf, 1000 + k % 50, pos, false, e.mout); CK(cudaDeviceSynchronize()); const double queued = (now() - a) / reps;
        std::vector<double> t; for (int k = 0; k < reps; ++k) { a = now(); e.mtp_step(e.hf, 1000 + k % 50, pos, false, e.mout); CK(cudaDeviceSynchronize()); t.push_back(now() - a); } std::sort(t.begin(), t.end());
        printf("position %d: %.1f us a call queued, %.1f us alone (median; p10 %.1f, p90 %.1f) -> %.1f s for %d positions at that cost\n", pos, 1e6 * queued, 1e6 * t[reps / 2], 1e6 * t[reps / 10], 1e6 * t[reps * 9 / 10], queued * (pos + 1), pos + 1);
        fflush(stdout);
    }
    return 0;
}
