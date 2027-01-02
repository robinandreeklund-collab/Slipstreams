// A launch in slices: the columns and the segments of each slice of SW columns, as if it were a launch of its own. Include in namespace q4.
//   <<<(B + 255) / 256, 256>>>; os, op: [slice][segment]
__global__ void k4_slices(const Col *cc, const Seg *cs, const Pend *pd, Col *oc, Seg *os, Pend *op, int B, int nseg, int SW) { PDL_WAIT();
    const int b = blockIdx.x * blockDim.x + threadIdx.x, ns = B / SW;
    if (b < B) { Col c = cc[b]; const int at = b % SW; c.back = min(c.back, at); c.rem = min(c.rem, SW - 1 - at); oc[b] = c; }
    for (int y = b; y < ns * nseg; y += gridDim.x * blockDim.x) {
        const int k = y / nseg; Seg g = cs[y % nseg]; const int a = max(g.col0, k * SW), e = min(g.col0 + g.n, (k + 1) * SW);
        g.pos0 += a - g.col0; g.n = max(0, e - a); g.col0 = g.n ? a - k * SW : 0; os[y] = g; op[y] = pd[y % nseg];
    }
}
