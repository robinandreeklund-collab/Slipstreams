// What the engine's shaders share. Buffers are reached by address; arguments are push constants.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
layout(buffer_reference, std430, buffer_reference_align = 4) buffer F { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer U { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer F2 { vec2 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer F4 { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) buffer U4 { uvec4 v[]; };
// What the processor writes before a launch, for each of its columns (struct ColIn of qwen4.h): a launch takes n tokens at
// positions base, base + 1 ..., a column each. The rotary tables come from the processor: the precision Vulkan promises for
// sin and cos is too low for this.
struct Col {
    int pos, tok, done, n;                                   // done: finished blocks of the attention's index, this position's included
    int base, odd, see, p1;                                  // odd: which half of the DeltaNet's ring holds the launch before; see: 1 + the image row that
                                                             // stands in for the token's embedding, 0: none
    float c[64], s[64], bc[64], bs[64];                      // this position's rotation, and that of the block it finishes
};
layout(buffer_reference, std430, buffer_reference_align = 4) buffer Step { Col c[]; };
float silu(float x) { return x / (1.0 + exp(-x)); }
float sigm(float x) { return 1.0 / (1.0 + exp(-x)); }
// log(1 + e^x). The promised precision of log near one is absolute, so a small result is summed as a series instead.
float softplus(float x) {
    const float e = exp(-abs(x)), t = e / (2.0 + e), q = t * t;
    return max(x, 0.0) + 2.0 * t * (1.0 + q * (1.0 / 3 + q * (1.0 / 5 + q * (1.0 / 7 + q * (1.0 / 9 + q * (1.0 / 11 + q * (1.0 / 13 + q * (1.0 / 15))))))));
}
