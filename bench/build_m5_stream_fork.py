"""Instrument only the generated credit CLI. Exclude warm-up and prefill."""
from pathlib import Path
import build_m5_stream_credit as credit

def instrument(src):
    before = "        e.spec_write(prompt, pick, pickc,"
    after = "        if (e.mtp_graph) fprintf(stderr,"
    if src.count(before)!=1 or src.count(after)!=1:
        raise ValueError("unmatched CLI boundaries")
    src = src.replace(before, r'''        if (!e.time_forks) die("fork profiler missing M5_TIME_FORKS");
        CK(cudaDeviceSynchronize());
        ForkTimes ft{};
        CK(cudaMemcpyToSymbol(g_fork_times, &ft, sizeof ft));
''' + before)
    src = src.replace(after, r'''        CK(cudaDeviceSynchronize());
        CK(cudaMemcpyFromSymbol(&ft, g_fork_times, sizeof ft));
        fprintf(stderr, "pilot_fork %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu\n",
            ft.layers, ft.fetch, ft.late, ft.exposed, ft.bad, ft.serial_layers,
            ft.serial_fetch, ft.shared_ns, ft.overlap_ns, ft.tail_ns, ft.routed_last);
        for (int p = 0; p <= bMaxVR; ++p) {
            const auto &w = ft.width[p];
            if (w.layers) fprintf(stderr, "pilot_width %d %llu %llu %llu %llu\n",
                p, w.layers, w.misses, w.exposed, w.fetch);
        }
''' + after)
    return src


src = instrument(credit.src)
Path(".stream-lab/m5_fork.cu").write_text(src,encoding="utf-8")
