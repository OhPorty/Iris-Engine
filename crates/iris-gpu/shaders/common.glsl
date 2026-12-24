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
};
const uint NONE = 0xFFFFFFFFu;
