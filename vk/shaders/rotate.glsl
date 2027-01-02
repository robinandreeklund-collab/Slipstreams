// The Hadamard rotation of K = 512 .. 4096 values by a workgroup of 256 lanes in eight subgroups, the stages in the order
// of fwht in engine/qformat.py, so that every sum rounds as it does there. The low bits of an index are taken in a lane's own
// registers, the next five between the lanes of a subgroup, and the last three after one exchange through shared memory.
// In (a lane's own arrays): v[r] = value ID * RV + r. Out: u[l * 8 + j] = value ID + 256 l + K / 8 * j, of which a lane holds some if ID < LOWS.
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_clustered : require
const int RV = K / 256, LW = (K + 2047) / 2048, LOWS = K / 8;
#define ID (int(gl_SubgroupID) * 32 + int(gl_SubgroupInvocationID))
shared float s[K];
float v[16], u[16];                                        // at their largest: sized by a specialization constant and passed to a function, they came out as zeros
void rotate() {
    const int id = ID, lane = int(gl_SubgroupInvocationID);
    [[unroll]] for (int h = 1; h < RV; h *= 2) [[unroll]] for (int r = 0; r < RV; ++r) if ((r & h) == 0) {
        precise const float a = v[r] + v[r + h], d = v[r] - v[r + h]; v[r] = a; v[r + h] = d;
    }
    [[unroll]] for (int b = 0; b < 5; ++b) [[unroll]] for (int r = 0; r < RV; ++r) {
        const float o = subgroupShuffleXor(v[r], 1u << b); precise const float a = v[r] + o, d = o - v[r]; v[r] = (lane >> b & 1) == 0 ? a : d;
    }
    [[unroll]] for (int r = 0; r < RV; ++r) s[id * RV + r] = v[r];
    barrier();
    [[unroll]] for (int l = 0; l < LW; ++l) {
        [[unroll]] for (int j = 0; j < 8; ++j) u[l * 8 + j] = id < LOWS ? s[id + 256 * l + LOWS * j] : 0.0;
        [[unroll]] for (int h = 1; h < 8; h *= 2) [[unroll]] for (int j = 0; j < 8; ++j) if ((j & h) == 0) {
            precise const float a = u[l * 8 + j] + u[l * 8 + j + h], d = u[l * 8 + j] - u[l * 8 + j + h]; u[l * 8 + j] = a; u[l * 8 + j + h] = d;
        }
    }
}
