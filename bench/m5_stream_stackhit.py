"""Diagnostic single-request toggle after dense and sparse prefill."""
from pathlib import Path
import m5_stream_hitpilot as hit

hit.replace("            int active=1;",'            int active=getenv("M5_STACK_HIT")?1:0;')
hit.replace('            fprintf(stderr,"m5: resident hit credit 116\\n");',
            '            fprintf(stderr,"m5: resident hit credit %d\\n",active*116);')
Path(".stream-lab/m5_stackhit.cu").write_text(hit.src,encoding="utf-8")
