"""Build a diagnostic variant changing only the split W1/W2 grid."""
from pathlib import Path

src=Path("engine/m5.cu").read_text(encoding="utf-8")
anchor="    bool time_forks ="
assert src.count(anchor)==1
src=src.replace(anchor,'''    int split_blocks = getenv("M5_SPLIT_GRID") && !strcmp(getenv("M5_SPLIT_GRID"), "32") ? 32 : fork_fetch_blocks;
'''+anchor)
for half in ("true","false"):
    old=f"k_fetch_part<{half}><<<fork_fetch_blocks,"
    assert src.count(old)==1
    src=src.replace(old,old.replace("fork_fetch_blocks","split_blocks"))
anchor="    if (e.split_refill) fprintf(stderr,"
assert src.count(anchor)==1
src=src.replace(anchor,r'''    if (e.split_refill) fprintf(stderr,"m5: split grid %d base %d\n", e.split_blocks, e.fork_fetch_blocks);
'''+anchor)
Path(".stream-lab/m5_splitgrid.cu").write_text(src,encoding="utf-8")
