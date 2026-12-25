"""Single-process CLI diagnostic with the same prompt retention as halfdocs."""
from pathlib import Path
import build_m5_stream_credit as cache
from m5_stream_prompt_credit import kernel

src=Path("engine/m5.cu").read_text(encoding="utf-8")
if src.count(cache.core)!=1 or src.count(cache.before)!=1:
    raise ValueError("unmatched CLI")
src=src.replace(cache.core,cache.helper+kernel+cache.candidate)
src=src.replace(cache.before,r"""
        if (!e.card_on || e.layers.size()!=29 || e.pt.etot<512 || e.pt.etot>8192 ||
            !e.file_read || !e.split_refill || e.place_clock || !e.use_file.empty() ||
            prompt.empty() || prompt.size()>1280) die("unsupported retention diagnostic");
        const unsigned scale=getenv("M5_PILOT_KEEP") ? (e.pt.etot<4096 ? 16u : 32u) : 0u;
        uint8_t zero[29*512]={};
        CK(cudaMemcpyToSymbol(pilot_credit,zero,sizeof zero));
        CK(cudaMemset(e.pt.ref,0,e.pt.etot));
        CK(cudaMemset(e.pt.use,0,29*512*sizeof(unsigned long long)));
        e.spec_reset(); e.spec_read(prompt);
        finish_prompt<<<29,512,0,e.sm>>>(e.pt,unsigned(prompt.size()),scale);
        CK(cudaStreamSynchronize(e.sm));
        fprintf(stderr,"prompt retention %u\n",scale);
""")
Path(".stream-lab/m5_promptkeep.cu").write_text(src,encoding="utf-8")
