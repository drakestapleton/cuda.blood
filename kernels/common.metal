#include <metal_stdlib>
using namespace metal;
constant uint FC_ROWS     [[function_constant(0)]];
constant uint FC_HEADS    [[function_constant(1)]];
constant uint FC_KV_HEADS [[function_constant(2)]];
constant uint FC_HEAD_DIM [[function_constant(3)]];
constant uint FC_CHUNK    [[function_constant(4)]];
struct MmParams   { uint n_in, n_out, n_rows, row_bytes; };
struct AttnParams { uint prefix_len, prefix_cap, tail_cap, agent_stride, n_prefix_parts, n_parts; float scale; uint pos0; };
struct NormParams { uint n_rows, n_embd; float eps; };
struct RopeParams { uint n_rows, n_heads, head_dim, head_stride; };
struct VecParams  { uint n, n_rows, row_bytes; };

constant float OM_LOG2E = 1.44269504088896340736f;
constant float OM_LN2   = 0.69314718055994530942f;

// Apple Silicon (Apple7/8/9/10) simdgroup_matrix<T,8,8> lane -> (row, col_pair) layout.
static inline uint2 sg_pos(uint lane) {
    return uint2(((lane >> 2) & 4u) | ((lane >> 1) & 3u), ((lane >> 2) & 2u) | (lane & 1u));
}
static inline float sg_row_max(float v) {
    v = max(v, simd_shuffle_xor(v, 1));
    return max(v, simd_shuffle_xor(v, 8));
}
static inline float sg_row_sum(float v) {
    v += simd_shuffle_xor(v, 1);
    return v + simd_shuffle_xor(v, 8);
}
