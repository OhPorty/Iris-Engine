// Shared by the mixture-of-experts kernels. Work is laid out in slots: each (token, expert) pair gets
// one, and every active expert starts on a multiple of 16, so a tile of 16 slots has one expert.
#include "common.glsl"
struct Pair {
    uint expert;
    float weight;
    uint slot;
    uint pad;
};
const uint FAR = 0x80000000u; // marks an expert outside VRAM
const uint ARGS = 64; // indirect dispatch sizes come first: 4 values each, then counts per expert
