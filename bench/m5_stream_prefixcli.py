from pathlib import Path
src=Path("engine/m5.cu").read_text(encoding="utf-8")
def change(a,b):
    global src
    assert src.count(a)==1,a
    src=src.replace(a,b)
a="//   --prefill-side  with"
change(a,"""//   --prefix-rows 1024|2048  optional grouped sparse CLI prefix, keeps --batch-max 512 for other batches.
//                   Reuses main-stream scratch. Larger prefixes require additional device memory.
"""+a)
change("    const bool compact_scores =", "    int prefix_rows = 0;  // fresh grouped CLI only, does not change graph keys or server scheduling\n    bool compact_scores =")
a='        if (a == "--sparse-prefill")'
change(a,"""        if (a == "--prefix-rows") {
            if (++i >= argc || e.prefix_rows || (std::string(argv[i]) != "1024" && std::string(argv[i]) != "2048"))
                die("--prefix-rows requires exactly one width, 1024 or 2048");
            e.prefix_rows = atoi(argv[i]);
            e.compact_scores = true;
            continue;
        }
"""+a)
a="    if (fixed_warmup && (!sparse4"
change(a,"""    if (e.prefix_rows && (!sparse4 || !e.mix_group || e.amix_from != 4096 || do_bench || bench_ch ||
                          bench_li || bench_win || bench_fe || round_test || !dump.empty() || all_logits))
        die("--prefix-rows requires --sparse-prefill --mix-group --amix-from 4096 without benchmarks or dumps");
"""+a)
change("e.batch_width_at(prompt.size(), 0) != 512", "e.batch_width_at(prompt.size(), 0) != (e.prefix_rows ? e.prefix_rows : 512)")
a="        // Only fresh CLI reads with full 512-token chunks before this tail."
change(a,"""        if (prefix_rows && !visual && pos % prefix_rows == 0 && left >= (size_t)prefix_rows &&
            etot >= 2 * mE && pos + prefix_rows <= std::min(ctx, aTOPK)) return prefix_rows;
"""+a)
change("P >= 64 && P <= 512;", "P >= 64 && P <= std::max(512, prefix_rows);")
change("std::max(std::max(bmax, visual_bmax), bDEF)", "std::max({bmax, visual_bmax, bDEF, prefix_rows})")
start=src.index("        tq = card<float>(W * big);")
end=src.index("        if (compact_scores) fprintf",start)
old=src[start:end].splitlines()
change(src[start:end],"""        tq = card<float>(W * big); tq2 = card<float>(W * big);
"""+old[2]+"""
        if (prefix_rows) {
            // GDP and attention are mutually exclusive. Dense follows their final writes on sm.
            // Keep the concurrent expert stream and both quantization buffers separate.
            const size_t gsize = W * (2*gC + 3*gOUT + gH + gH*gHH + gH*gPRE);
            const size_t asize = W * (2*aOUT + 2*aHD) + score_values;
            h1 = card<float>(std::max({gsize, asize, W*big}));
            qkv = h1; cv = qkv + W*gC; gate = cv + W*gC; dec = gate + W*gOUT;
            bet = dec + W*gH; go = bet + W*gH*gHH; gy = go + W*gOUT; gpre = gy + W*gOUT;
            aq = h1; ak = aq + W*aOUT; av = ak + W*aHD; ao = av + W*aHD; scores = ao + W*aOUT;
            if (gpre + W*gH*gPRE != h1 + gsize || scores + score_values != h1 + asize)
                die("invalid prefix scratch extent");
        } else {
            h1 = card<float>(W * big);
    """+old[1]+"\n    "+old[3].split(" mask =")[0]+"""
        }
        mask = card<uint8_t>(ctx);
""")
change("ehall = card<float>(W * mEK * mEH);","ehall = card<float>((prefix_rows ? bDEF : W) * mEK * mEH);")
a="    void exps(const EP *d, int P) {"
change(a,a+"""
        if (prefix_rows && P > bDEF) {
            // Expert placement spans the entire prefix batch. Only tile the hidden activations.
            if (share_exp || exp_mode || P > prefix_rows) die("unsupported prefix expert tile");
            for (int i = 0; i < P; i += bDEF) {
                const int count = std::min(P - i, bDEF);
                k_exp1<<<dim3(mEK * (mEH / 32), count), 32 * ET, 0, sm>>>(d+i, zq+i*mEL, ehall, bf, act_quant);
                k_exp2<<<dim3(mEL, count), 32 * mEK, 0, sm>>>(d+i, ehall, r+i*mEL);
            }
            return;
        }
""")
Path(".stream-lab/m5_prefixcli.cu").write_text(src,encoding="utf-8")
