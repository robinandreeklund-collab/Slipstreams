"""Normalize retention using every prompt chunk, after reading the last one."""
from pathlib import Path
import build_m5_stream_docs as docs
import build_m5_stream_credit as cache

kernel = r"""
__device__ uint8_t pilot_credit[29*512];
__global__ void finish_prompt(PlaceTab t, unsigned length, unsigned scale) {
    const int id=blockIdx.x*512+threadIdx.x;
    // Each expert owns at most one slot. The MTP layer gets zero credit.
    const unsigned count=unsigned(t.use[id]);
    const unsigned value=blockIdx.x<28 ? count*scale*128u/length : 0u;
    const uint8_t credit=uint8_t(min(value,255u));
    pilot_credit[id]=credit;
    const int slot=t.place[id];
    if (slot>=0) t.ref[slot]=credit;
}
"""
src = docs.src
for anchor,new in (
    (cache.core,cache.helper+kernel+cache.candidate),
    ("    for (int seq=0;seq<16;++seq) {",r"""    if (!e.one_pass || !e.card_on || e.layers.size()!=29 || e.pt.etot<512 ||
        e.pt.etot>8192 || e.place_clock || !e.use_file.empty()) die("unsupported docs configuration");
    const unsigned scale=std::getenv("M5_PILOT_KEEP") ? (e.pt.etot<4096 ? 16u : 32u) : 0u;
    fprintf(stderr,"pilot retention %u\n",scale);
    for (int seq=0;seq<16;++seq) {"""),
    ("e.spec_reset(); e.spec_read(prompt);", """uint8_t zero[29*512]={};
        CK(cudaMemcpyToSymbol(pilot_credit,zero,sizeof zero));
        CK(cudaMemset(e.pt.ref,0,e.pt.etot));
        e.spec_reset(); e.spec_read(prompt);
        CK(cudaDeviceSynchronize());
        int read_stats[4];
        CK(cudaMemcpy(read_stats,e.pt.stat,sizeof read_stats,cudaMemcpyDeviceToHost));
        fprintf(stderr,"prompt stats %d %d %d\\n",seq,read_stats[1],read_stats[3]);
        finish_prompt<<<29,512>>>(e.pt,unsigned(prompt.size()),scale);
        CK(cudaDeviceSynchronize());""")):
    if src.count(anchor)!=1:
        raise ValueError(anchor[:70])
    src = src.replace(anchor,new)
Path(".stream-lab/m5_resident_dockeep.cu").write_text(src,encoding="utf-8")
