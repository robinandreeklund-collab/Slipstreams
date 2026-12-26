"""Build the checked-in CLI at the same compilation path as its original candidate."""
from pathlib import Path
Path(".stream-lab/m5_prefixcli.cu").write_text(Path("engine/m5.cu").read_text(encoding="utf-8"),encoding="utf-8")
