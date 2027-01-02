// Sums over a subgroup's 32 lanes, n = 4 .. 32 of them at once: the sums over all lanes of d[0 .. n - 1]. A step halves what a lane
// holds and adds the other half's lane, so 32 sums take 31 exchanges, where a sum at a time takes five each; with fewer sums the
// last steps only add. Lane l leaves with sum l / (32 / n). Every sum is the same tree whatever n is and whichever lane it ends in,
// so a value does not depend on which others are summed beside it.
#extension GL_KHR_shader_subgroup_shuffle : require
float d[32];
float fold(const int n) {
    const int lane = int(gl_SubgroupInvocationID);
    [[unroll]] for (int k = 0; k < 5; ++k) {
        const int h = 16 >> k, m = n >> (k + 1); const bool up = (lane & h) != 0;
        if (m > 0) { [[unroll]] for (int i = 0; i < m; ++i) { const float keep = up ? d[i + m] : d[i], give = up ? d[i] : d[i + m]; precise const float s = keep + subgroupShuffleXor(give, uint(h)); d[i] = s; } }
        else { precise const float s = d[0] + subgroupShuffleXor(d[0], uint(h)); d[0] = s; }
    }
    return d[0];
}
