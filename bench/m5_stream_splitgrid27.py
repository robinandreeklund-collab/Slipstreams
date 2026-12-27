r"""Generate the offline wide-reader sweep without compiling or launching it.

From the repository root run py -3.13 -B bench\m5_stream_splitgrid27.py,
then .stream-lab\build-splitgrid27.cmd in the usual CUDA build environment.
Use --split-ids with M5_SPLIT_GRID27=32, 48, 64 or 96 and M5_FORK_FETCH_BLOCKS=64.
"""
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
LAB = ROOT / ".stream-lab"


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one occurrence of {old!r}")
    return source.replace(old, new)


def main(combined=False):
    engine = (ROOT / "engine/m5.cu").read_text(encoding="utf-8")
    server = (ROOT / "engine/serve_m5.cu").read_text(encoding="utf-8")
    if combined:
        import m5_stream_widehit27 as hit
        engine = hit.hit.src
        server = replace_once(hit.s, '#include "m5_widehit27.cu"', '#include "m5.cu"')
    server = replace_once(server, '#include "m5.cu"', '#include "m5_splitgrid27.cu"')
    member = "    bool time_forks ="
    engine = replace_once(engine, member, "    int split_grid27 = fork_fetch_blocks;\n" + member)
    for half, stream in (("false", "sm"), ("true", "refill")):
        launch = f"k_fetch_part<{half}><<<fork_fetch_blocks,BT,0,{stream}>>>"
        engine = replace_once(engine, launch, launch.replace("fork_fetch_blocks", "split_grid27"))

    guard = "    if (sv.e.split_refill) {\n#ifdef M5_ROW2_RESIDENT"
    server = replace_once(server, guard, r'''    if (sv.e.split_refill) {
        const char *grid27 = getenv("M5_SPLIT_GRID27");
        if (!grid27 || (strcmp(grid27, "32") && strcmp(grid27, "48") &&
                        strcmp(grid27, "64") && strcmp(grid27, "96")) ||
            sv.e.fork_fetch_blocks != 64) {
            fprintf(stderr, "--split-ids requires M5_SPLIT_GRID27=32|48|64|96 and M5_FORK_FETCH_BLOCKS=64\n");
            return 2;
        }
        sv.e.split_grid27 = atoi(grid27);
        fprintf(stderr, "split-grid27=%d base=%d\n", sv.e.split_grid27, sv.e.fork_fetch_blocks);
#ifdef M5_ROW2_RESIDENT''')
    name = "widecombo27" if combined else "splitgrid27"
    folder = LAB / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "m5_splitgrid27.cu").write_text(engine, encoding="utf-8")
    (folder / "serve_m5.cu").write_text(server, encoding="utf-8")
    build = r"""@echo off
setlocal
pushd "%~dp0" || exit /b 1
set "dims="
set /p dims=<"%USERPROFILE%\.cache\inferensmotor\mistral5-nano-packed\m5-dims.txt"
if not defined dims goto failed
nvcc -O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a -fmad=false -DM5_FLOAT_SUMS %dims% -I ..\engine -o m5_splitgrid27.exe splitgrid27\serve_m5.cu -lcublas -lws2_32 || goto failed
popd
exit /b 0
:failed
popd
exit /b 1
"""
    (LAB / f"build-{name}.cmd").write_text(build.replace("splitgrid27",name), encoding="ascii")


if __name__ == "__main__":
    main()
