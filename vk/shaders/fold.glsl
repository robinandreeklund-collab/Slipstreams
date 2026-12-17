// Sums over a subgroup's 32 lanes, 32 of them at once: lane l leaves with the sum over all lanes of d[l]. A step halves what a lane
// holds and adds the other half's lane, so it is 31 exchanges for 32 sums, where a sum at a time is five each. Every sum is the
// same tree whichever lane it ends in, so a value does not depend on which others are summed beside it.
#extension GL_KHR_shader_subgroup_shuffle : require
float d[32];
float fold() {
    const int lane = int(gl_SubgroupInvocationID);
    [[unroll]] for (int h = 16; h > 0; h >>= 1) {
        const bool up = (lane & h) != 0;
        [[unroll]] for (int i = 0; i < h; ++i) { const float keep = up ? d[i + h] : d[i], give = up ? d[i] : d[i + h]; precise const float s = keep + subgroupShuffleXor(give, uint(h)); d[i] = s; }
    }
    return d[0];
}
