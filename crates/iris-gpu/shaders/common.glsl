#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_control_flow_attributes : require
// 4-bit packing: in each u32, the low nibbles of the 4 bytes hold weights 0-3 and the high nibbles
// hold weights 4-7. half4(v, 0 or 1) returns 4 of them as sign-extended bytes.
uint half4(uint v, uint h) {
    uint x = ((v >> (4 * h)) & 0x0F0F0F0Fu) ^ 0x08080808u;
    return ((x | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
}

// Storage order: rows (or tokens) are grouped into panels of 16. Within a panel, the 32-value
// groups of all 16 rows sit side by side, so one 16-row tile is one contiguous block.
// Returns the index of the 32-value group g of a row; scales use the same index.
#define GROUP(row, g) ((((row) / 16) * (K / 32) + (g)) * 16 + (row) % 16)

// One entry per token in the batch.
struct Token {
    uint id;
    uint seq;
    uint pos;
    uint row; // row in the output, or NONE
    uint first; // where this sequence's tokens start in the batch
    uint count; // and how many there are
    uint from, to; // copies of recurrent state to start from (first token) and to save to, or NONE
};
const uint NONE = 0xFFFFFFFFu;

// GPUs may truncate when converting to f16, and compilers see through attempts to correct it afterwards.
// This rounds to the nearest value on the bits. Values too small for a normal f16 don't matter here.
// `v` must not be negative.
float16_t nearest(float v) {
    uint b = floatBitsToUint(v);
    if (b < 0x38800000u || b >= 0x477FF000u) return float16_t(v);
    uint h = (b - 0x38000000u) >> 13, rest = b & 0x1FFFu;
    h += uint(rest > 0x1000u || (rest == 0x1000u && (h & 1u) == 1u));
    return uint16BitsToHalf(uint16_t(h));
}
f16vec4 nearest4(vec4 v) {
    return f16vec4(nearest(abs(v.x)), nearest(abs(v.y)), nearest(abs(v.z)), nearest(abs(v.w))) * f16vec4(sign(v));
}
