"""Single-request CLI fork. Reset credit at eviction and coalesce resident hits."""
from pathlib import Path
src=Path("engine/m5.cu").read_text(encoding="utf-8")


def replace(a,b):
    global src
    if src.count(a)!=1:
        raise ValueError(a)
    src=src.replace(a,b)


anchor="template<bool Revisit = false> __device__ __forceinline__ void place_core"
replace(anchor,"__device__ uint8_t hit_credit[8192];\n__device__ int hit_active;\n"+anchor)
anchor="            t.used[pl] = clk;\n"
replace(anchor,anchor+"            if (hit_active) atomicExch(&miss[e],-1);\n")
anchor="#ifdef M5_TRACE_REUSE\n    if (visit < 32 && miss[tid])"
replace(anchor,"""    if (miss[tid]<0) {
        const int pl=place[tid];
        hit_credit[pl]=uint8_t(min(255u,unsigned(hit_credit[pl])+116u));
        miss[tid]=0;
    }
"""+anchor)
anchor="            const unsigned long long k = ((unsigned long long)stamp << 32)"
replace(anchor,"            if (t.used[i]==clk) continue;\n            if (hit_active) stamp+=hit_credit[i];\n"+anchor)
replace("if ((uint32_t)(b >> 32) == clk) t.stat[0] = 1;","if (t.used[pl] == clk) t.stat[0] = 1;")
anchor="            t.owner[pl] = li * mE + e; t.used[pl] = clk; place[e] = pl;"
replace(anchor,anchor+"\n            if (hit_active) hit_credit[pl]=0;")
anchor="            e.spec_read(prompt, 0, &widths, 0, {}, 0, true);"
replace(anchor,anchor+r"""
            if(!e.card_on || e.pt.etot>8192 || e.layers.size()!=29 || !e.use_file.empty() || e.place_clock)
                die("unsupported hit profile");
            CK(cudaStreamSynchronize(e.sm));
            int active=1;
            CK(cudaMemcpyToSymbol(hit_active,&active,sizeof(active)));
            fprintf(stderr,"m5: resident hit credit 116\n");""")
if __name__=="__main__":
    Path(".stream-lab/m5_hitpilot.cu").write_text(src,encoding="utf-8")
