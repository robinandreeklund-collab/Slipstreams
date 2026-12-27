"""Offline-only wide reader retention experiment, resetting credit at every request."""
from pathlib import Path
import m5_stream_hitpilot as hit
from m5_stream_splitgrid27 import replace_once

folder=Path(".stream-lab/widehit27")
folder.mkdir(exist_ok=True)
(folder/"m5_widehit27.cu").write_text(hit.src,encoding="utf-8")
s=Path("engine/serve_m5.cu").read_text(encoding="utf-8")
s=replace_once(s,'#include "m5.cu"','#include "m5_widehit27.cu"')
anchor="    if (sv.e.split_refill) {\n#ifdef M5_ROW2_RESIDENT"
s=replace_once(s,anchor,r"""
    const char *credit27 = getenv("M5_CREDIT27");
    if (script.empty() || !sv.e.split_refill || !credit27 ||
        (strcmp(credit27,"0") && strcmp(credit27,"116"))) {
        fprintf(stderr,"widehit27 requires --ids --split-ids and M5_CREDIT27=0|116\n");
        return 2;
    }
"""+anchor)
anchor="        if (lr) lr->refill.stop(e); e.reset();"
s=replace_once(s,anchor,anchor+r"""
        if (!e.card_on || e.pt.etot!=2262 || e.layers.size()!=29 || !e.use_file.empty() || e.place_clock)
            m5::die("unsupported widehit27 profile");
        CK(cudaDeviceSynchronize());
        int disabled27=0;
        CK(cudaMemcpyToSymbol(m5::hit_active,&disabled27,sizeof(int)));
        uint8_t credits27[8192]={};
        CK(cudaMemcpyToSymbol(m5::hit_credit,credits27,sizeof(credits27)));
""")
anchor="            FetchStats before = {}; if (fetch_stats) before = fetch_snapshot();"
s=replace_once(s,anchor,anchor+r"""
            CK(cudaDeviceSynchronize());
            int active27=!strcmp(getenv("M5_CREDIT27"),"116");
            CK(cudaMemcpyToSymbol(m5::hit_active,&active27,sizeof(int)));
            fprintf(stderr,"m5: widehit27 credit=%d\n",active27*116);
""")
(folder/"serve_m5.cu").write_text(s,encoding="utf-8")
build=Path("bench/build_m5_stream_widesplit.cmd").read_text().replace("m5_widesplit.exe","m5_widehit27.exe").replace(r"..\engine\serve_m5.cu",r"widehit27\serve_m5.cu")
Path(".stream-lab/build-widehit27.cmd").write_text(build,encoding="ascii")
