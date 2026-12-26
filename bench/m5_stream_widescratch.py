"""Diagnostic 1024-row prefill with bounded scratch. No production changes."""
from pathlib import Path
import m5_stream_wideprefix as pilot

change=pilot.change
change('const bool compact_scores = getenv("M5_COMPACT_SCORES") && atoi(getenv("M5_COMPACT_SCORES")) == 1;',
       'const bool compact_scores = true;')
start=pilot.src.index("        tq = card<float>(W * big);")
end=pilot.src.index("        if (compact_scores) fprintf",start)
# On the main stream a block runs GDP or attention, then dense. The side
# stream can overlap either, so its scratch and quantization remain separate.
change(pilot.src[start:end],r"""
        tq = card<float>(W * big); tq2 = card<float>(W * big);
        const size_t score_values = m5_score_elements(W, aQH, ctx, aTOPK, round_capacity(), compact_scores);
        const size_t gsize=W*(2*gC+3*gOUT+gH+gH*gHH+gH*gPRE);
        const size_t asize=W*(2*aOUT+2*aHD)+score_values;
        const size_t arena=std::max({gsize,asize,W*big});
        h1=card<float>(arena);
        qkv=h1; cv=qkv+W*gC; gate=cv+W*gC; dec=gate+W*gOUT;
        bet=dec+W*gH; go=bet+W*gH*gHH; gy=go+W*gOUT; gpre=gy+W*gOUT;
        aq=h1; ak=aq+W*aOUT; av=ak+W*aHD; ao=av+W*aHD; scores=ao+W*aOUT;
        if (W!=1024 || gpre+W*gH*gPRE!=h1+gsize || scores+score_values!=h1+asize)
            die("invalid pilot scratch extent");
        mask=card<uint8_t>(ctx);
        fprintf(stderr,"m5: scratch pilot %zu %zu %d\n",W,arena*4,128);
""")
change("ehall = card<float>(W * mEK * mEH);","ehall = card<float>(128ULL * mEK * mEH);")
anchor="    void exps(const EP *d, int P) {"
# Tile only the hidden activations. Placement and expert fetch remain
# one pass across all rows. Each projection keeps the original arithmetic.
change(anchor,anchor+"""
        if (P>128) {
            if (share_exp || exp_mode || P>1024) die("unsupported expert tile");
            for (int i=0;i<P;i+=128) {
                int count=std::min(P-i,128);
                k_exp1<<<dim3(mEK*(mEH/32),count),32*ET,0,sm>>>(d+i,zq+i*mEL,ehall,bf,act_quant);
                k_exp2<<<dim3(mEL,count),32*mEK,0,sm>>>(d+i,ehall,r+i*mEL);
            }
            return;
        }
""")
import sys
single=sys.argv[1:]==["--single"]
if single:
    for old in ("e.bmax=1024;", "P >= 64 && P <= 1024;", "e.batch_width_at(prompt.size(), 0) != 1024",
                "W!=1024", "exp_mode || P>1024"):
        change(old,old.replace("1024","2048"))
    change("limit==1024 && (pos==0 || pos==1024) && left>=1024","limit==2048 && pos==0 && left>=2048")
    change("pos+1024<=ctx && pos+1024<=aTOPK) return 1024;", "pos+2048<=ctx && pos+2048<=aTOPK) return 2048;")
if pilot.timing:
    change('if (getenv("M5_WIDE_PREFIX")) e.bmax=1024;', 'e.bmax=getenv("M5_WIDE_PREFIX") ? 2048 : 1024;')
    change("P >= 64 && P <= 1024;", "P >= 64 && P <= 2048;")
    change("W!=1024","(W!=1024 && W!=2048)")
    change("exp_mode || P>1024","exp_mode || P>2048")
    anchor="        if (!visual && limit==1024"
    change(anchor,"""        if (!visual && limit==2048 && pos==0 && left>=2048 &&
            etot>=2*mE && 2048<=ctx && 2048<=aTOPK) return 2048;
"""+anchor)
    line=next(v for v in pilot.src.splitlines() if "m5: scratch pilot" in v)
    change(line,"")
name="singletime" if pilot.timing else "singleprefix" if single else "widescratch"
Path(f".stream-lab/m5_{name}.cu").write_text(pilot.src,encoding="utf-8")
