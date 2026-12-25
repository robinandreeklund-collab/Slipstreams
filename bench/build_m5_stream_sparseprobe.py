"""Diagnostic GPU prefill crossover immediately past M5's 2048-position top-k."""
from pathlib import Path
import subprocess

# Reproduce the original diagnostic independently of later CLI changes.
src=subprocess.check_output(["git","cat-file","blob","f1a8f7b6c4c741352b23105242ee46fb55ee2346:engine/m5.cu"]).decode("utf-8")
a="            int P = batch_width(ids.size() - i); const bool last = i + std::max(P, 1) == ids.size();"
if src.count(a)!=1:
    raise ValueError("spec_read scheduler drift")
src=src.replace(a,r"""            int P = batch_width(ids.size() - i);
            if (probe_width && i>=aTOPK && ids.size()-i>=probe_width) P=probe_width;
            const bool last = i + std::max(P, 1) == ids.size();""")
a="    void spec_read(const std::vector<int> &ids,"
if src.count(a)!=1:
    raise ValueError("missing spec_read")
src=src.replace(a,"    int probe_width = 0;\n"+a)
a="e.spec_reset(); e.spec_read(prompt);"
if src.count(a)!=1:
    raise ValueError("CLI anchor drift")
src=src.replace(a,r"""
        static_assert(aTOPK==2048);
        if (!e.card_layer(true) || !e.card_layer(false) || !e.mask_on() ||
            e.win_rows || e.win_check || e.round_capacity()<4 || e.bmax!=512 ||
            e.prefill_side || !e.file_read || !e.side_pick || e.spec_fixed!=1 ||
            e.visual || prompt.size()<=aTOPK || prompt.size()>2560)
            die("unsupported probe configuration");
        const char *test=getenv("M5_PROBE_WIDTH");
        if (!test || (strcmp(test,"0") && strcmp(test,"4"))) die("invalid probe width");
        e.probe_width=atoi(test);
        std::vector<int> widths;
        e.spec_reset(); e.spec_read(prompt,0,&widths);
        fprintf(stderr,"GPU mask probe %d",e.probe_width);
        for (int w:widths) fprintf(stderr," %d",w);
        fprintf(stderr,"\n");
        e.probe_width=0;
""")
Path(".stream-lab/m5_sparseprobe.cu").write_text(src,encoding="utf-8")
