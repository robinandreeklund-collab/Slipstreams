"""Diagnostic-only switch for the existing stable grouping kernel."""
from pathlib import Path
src=Path("engine/m5.cu").read_text(encoding="utf-8")
def change(a,b):
    global src
    if src.count(a)!=1:
        raise ValueError(a)
    src=src.replace(a,b)
change("bool mix_group = false;", "bool mix_group = true; long long grouped_sites=0;")
a="                if (abucket >= amix_from && mix_group) k_amix_group<<<"
change(a,"                if (abucket >= amix_from && mix_group && P==2 && snapping) ++grouped_sites;\n"+a)
a="    if (e.split_refill) fprintf(stderr,"
change(a,'    fprintf(stderr,"m5: grouped verifier sites %lld\\n",e.grouped_sites);\n'+a)
Path(".stream-lab/m5_mixgroup.cu").write_text(src,encoding="utf-8")
