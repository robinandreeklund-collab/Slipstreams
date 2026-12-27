r"""Generate an offline wide-reader scratch experiment from the current engine.

From the repository root in the CUDA build environment:
    py -3.13 -B bench\m5_stream_scratch27.py
    .stream-lab\build-scratch27.cmd

Use .stream-lab\m5_scratch27.exe with the widesplit --ids command and
ENGINE_CTX=4096. Set M5_SCRATCH27=1 for the candidate. Unset it or use 0
for the original allocations in the same binary. Keep the environment and
cache size identical across arms. No KV, score stride or snapshot changes.
"""
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / ".stream-lab"


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected exactly one occurrence of {old!r}")
    return source.replace(old, new)


def main(combined=False):
    engine = (ROOT / "engine/m5.cu").read_text(encoding="utf-8")
    server = (ROOT / "engine/serve_m5.cu").read_text(encoding="utf-8")
    if combined:
        from m5_stream_widecapacity27 import generate
        generate()
        origin = LAB / "widecapacity27"
        engine = (origin / "m5_splitgrid27.cu").read_text(encoding="utf-8")
        server = replace_once((origin / "serve_m5.cu").read_text(encoding="utf-8"),
                              '#include "m5_splitgrid27.cu"', '#include "m5.cu"')
    server = replace_once(server, '#include "m5.cu"', '#include "m5_scratch27.cu"')
    engine = replace_once(engine, "    bool split_refill = false;",
                          "    bool split_refill = false;\n    bool scratch27 = false;")
    setup = "    sv.e.setup(sv.ctx + (sv.spec ? m5::bVR + 2 : 0));"
    server = replace_once(server, setup, r'''    const char *scratch27 = getenv("M5_SCRATCH27");
    if (scratch27 && strcmp(scratch27, "0") && strcmp(scratch27, "1")) {
        fprintf(stderr, "M5_SCRATCH27 requires 0 or 1\n");
        return 2;
    }
    sv.e.scratch27 = scratch27 && !strcmp(scratch27, "1");
    if (sv.e.scratch27 && (!sv.e.split_refill || sv.ctx != 4096 || sv.e.bmax != 256 ||
            sv.e.visual_bmax || sv.e.prefix_rows || sv.e.expert_budget_auto ||
            !(sv.e.ecache_gb > 0) || sv.e.packed_trunk_kv || sv.e.packed_mtp_kv)) {
        fprintf(stderr, "scratch27 requires --split-ids, ENGINE_CTX=4096, --batch-max 256, "
                        "fixed expert cache, standard KV and no visual or prefix overrides\n");
        return 2;
    }
''' + setup)

    # The existing prefix allocation overlays mutually exclusive mixers and
    # the subsequent dense FFN on sm. Leave side-stream experts, tq2, and
    # the batch scheduler (including prefix_rows and ehall) alone.
    engine = replace_once(engine, "        if (prefix_rows) {\n            // GDP and attention",
                          "        if (prefix_rows || scratch27) {\n            // GDP and attention")
    extent = '                die("invalid prefix scratch extent");'
    engine = replace_once(engine, extent, extent + r'''
            if (scratch27) {
                const size_t arena = std::max({gsize, asize, W*big});
                const size_t saved = (gsize + asize + W*big - arena) * sizeof(float);
                fprintf(stderr, "m5: scratch27 rows=%zu arena_bytes=%zu overlay_saved=%zu\n",
                        W, arena * sizeof(float), saved);
            }''')

    # expert_place returns nullptr only with zero capacity. Keep the
    # fallback allocation on the control path and fail closed before warmup
    # if this experiment did not actually obtain a cache.
    reserve = "ew = card<uint8_t>((size_t)mEK * eBYTES);"
    engine = replace_once(engine, reserve, "ew = scratch27 ? nullptr : card<uint8_t>((size_t)mEK * eBYTES);")
    ready = "        use_read();\n        if (lock_experts) {"
    engine = replace_once(engine, ready, r'''        if (scratch27) {
            if (ecap < mEK || etot < 2*mE || !ebase)
                die("scratch27 requires a contiguous expert cache of at least two layers");
            fprintf(stderr, "m5: scratch27 slots=%d ew_saved=%zu\n", etot, (size_t)mEK * eBYTES);
        }
''' + ready)
    fallback = "slot = ew + (size_t)k * eBYTES;"
    if engine.count(fallback)!=2:
        raise ValueError(fallback)
    engine = engine.replace(fallback,
                          'if (!ew) die("scratch27 lost expert cache capacity"); ' + fallback)

    build = r"""@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "dims="
set /p dims=<"%USERPROFILE%\.cache\inferensmotor\mistral5-nano-packed\m5-dims.txt"
if not defined dims goto failed
nvcc -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a -fmad=false -DM5_FLOAT_SUMS %dims% -I ..\engine -o m5_scratch27.exe scratch27\serve_m5.cu -lcublas -lws2_32 || goto failed
popd
exit /b 0
:failed
popd
exit /b 1
"""
    name = "widearena27" if combined else "scratch27"
    folder = LAB / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "m5_scratch27.cu").write_text(engine, encoding="utf-8")
    (folder / "serve_m5.cu").write_text(server, encoding="utf-8")
    (LAB / f"build-{name}.cmd").write_text(build.replace("scratch27",name), encoding="ascii")


if __name__ == "__main__":
    main()
