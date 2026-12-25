"""Prepare the combined opt-in CLI candidate. Only writes to the lab."""
from pathlib import Path
import subprocess
import sys

subprocess.run([sys.executable,"-B","bench/build_m5_stream_halves.py","--standalone"],check=True)
src=Path(".stream-lab/m5_halfaudit.cu").read_text(encoding="utf-8")


def once(a,b):
    global src
    if src.count(a)!=1:
        raise ValueError(a)
    src=src.replace(a,b)


src=src.replace("pilot_half","k_fetch_part").replace("halves","split_refill")
once("e.spec_fixed!=1 || e.copy_min!=0", "e.spec_fixed != 1 || e.copy_min != 0")
once("if (split_refill && P==2) {","if (split_refill && P == 2) {")
once("            ++half_sites;", """            // The projections read disjoint byte ranges. Start W2 transfer
            // once W1 weights are resident and join it before the second product.
            ++half_sites;""")
anchor="//   --split-refill"
once(anchor,"//   --file-order    read contiguous MXFP4 experts in shard order into their original slots\n"+anchor)
anchor="    bool split_refill = false;"
once(anchor,"    bool file_order = false;\n"+anchor)
anchor='        if (a == "--split-refill")'
once(anchor,'''        if (a == "--file-order") { e.file_order = true; continue; }
'''+anchor)
anchor='    if (e.split_refill && (!e.prefill_side'
once(anchor,'''#ifdef M5_ROW2_RESIDENT
    if (e.file_order || e.split_refill) die("--file-order and --split-refill require the standard MXFP4 layout");
#endif
    if (e.file_order && (row || !e.side_pick || !e.lock_experts || !e.map_experts))
        die("--file-order requires --side-pick and mapped experts");
'''+anchor)
anchor=")); if (spec) warm = true; if (e.mtp_on && !no_screen)"
once(anchor,'''));
    if ((e.file_order || e.split_refill) && (!e.card_layer(true) || !e.map_experts))
        die("requested GPU expert path unavailable");
    if (spec) warm = true; if (e.mtp_on && !no_screen)''')
a=src.index("                std::atomic<size_t> next{0};",src.index("// filled now, by a few threads"))
b=src.index("                packed_experts = todo.size();",a)
body=src[a:b]
assert body.count("                        const size_t want[4]")==1
once(body,'''#ifndef M5_ROW2_RESIDENT
                // The release uses lexical IDs. Visit adjacent file ranges together,
                // keeping layer and expert IDs as the destination, never the loop index.
                if (file_order) {
                    if (!map_experts || todo.empty()) die("--file-order requires all experts mapped");
                    const size_t want[4] = {e1c, e1s_raw, e2c, e2s_raw};
                    static_assert(e1c + e1s_raw + e2c + e2s_raw == eBYTES);
                    for (const auto &t : todo) {
                        const ERec &x = experts[layers[t.first].first + t.second];
                        if (x.shard[0] >= shards.size()) die("invalid expert shard");
                        const auto &s = shards[x.shard[0]];
                        if (!s.open || x.off[0] < s.header || !m5_pack_range_valid(x.off[0], eBYTES, s.map.n))
                            die("invalid expert range");
                        size_t at = 0;
                        for (int k = 0; k < 4; ++k) {
                            if (x.shard[k] != x.shard[0] || x.bytes[k] != want[k] || x.off[k] != x.off[0] + at)
                                die("--file-order requires contiguous expert tensors");
                            at += want[k];
                        }
                    }
                    std::sort(todo.begin(), todo.end(), [&](const auto &a, const auto &b) {
                        const ERec &x = experts[layers[a.first].first + a.second];
                        const ERec &y = experts[layers[b.first].first + b.second];
                        return std::make_pair(x.shard[0], x.off[0]) < std::make_pair(y.shard[0], y.off[0]);
                    });
                }
#endif
''' + body.replace("                        const size_t want[4]",'''                        if (file_order) {
                            const auto *p = shards[x.shard[0]].map.p + x.off[0];
                            memcpy(elock[li] + (size_t)e * eBYTES, p, eBYTES);
                            (void)VirtualUnlock((void *)p, eBYTES);
                            ehave[li][e] = 1;
                            continue;
                        }
                        const size_t want[4]''')+r'''                if (file_order) fprintf(stderr, "m5: file-order experts %zu\n", todo.size());
''')
Path(".stream-lab/m5_combined.cu").write_text(src,encoding="utf-8")
