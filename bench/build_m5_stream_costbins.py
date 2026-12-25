"""Profile layer costs on the fresh costdoc panel."""
from pathlib import Path
from build_m5_stream_costdoc import src
from build_m5_stream_binsdoc import instrument_bins
from build_m5_stream_fork import instrument

Path(".stream-lab/m5_resident_costbins.cu").write_text(instrument_bins(instrument(src)),encoding="utf-8")
