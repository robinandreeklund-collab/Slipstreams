"""Diagnostic toggle for the fixed one-draft CLI, preserving graph capture."""
from pathlib import Path
src=Path("engine/m5.cu").read_text(encoding="utf-8")
old="        if (mtp_on && scr_on) spec_calibrate();"
if old not in src:
    old="        if (mtp_on && scr_on && !fixed_warmup) spec_calibrate();"
assert src.count(old)==1
src=src.replace(old,r'''        const char *trial = getenv("M5_FIXED_SKIP_CAL");
        const bool skip = trial && !strcmp(trial,"1") && spec_fixed==1 && copy_min==0 && split_refill;
        if (mtp_on && scr_on) {
            if (!skip) spec_calibrate();
            fprintf(stderr,"m5: fixed calibration skipped %d\n",int(skip));
        }''')
Path(".stream-lab/m5_fixedcal.cu").write_text(src,encoding="utf-8")
