"""Shared per-expert retention after all prompt chunks."""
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
