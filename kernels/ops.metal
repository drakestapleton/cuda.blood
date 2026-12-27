// Optimized small kernels: embedding lookup, RMS norm, RoPE, KV store, SwiGLU, add, argmax.
// Preserves bit-exact NumPy Cody-Waite RoPE (so KV cache halves match upstream bit-for-bit)
// while vectorizing float2/half2 memory transactions, specializing Llama-3.2-3B norms, and
// using hardware exp2 in SwiGLU.

kernel void embed_q6_K(device const uint *token [[buffer(0)]], device const uchar *weight [[buffer(1)]],
                       device float *out [[buffer(2)]], constant VecParams &p [[buffer(3)]],
                       uint2 gid [[thread_position_in_grid]]) {
    const uint j = gid.x, row = gid.y;
    if (j >= p.n || row >= p.n_rows) return;
    device const uchar *b = weight + ulong(token[row]) * p.row_bytes + ulong(j / 256) * 210;
    const uint k = j % 256;
    const uint h = k / 128, r = k % 128, quad = r / 32, i = r % 32;
    device const uchar *lo = b + 64 * h;
    device const uchar *hi = b + 128 + 32 * h;
    const uchar l = lo[i + (quad & 1) * 32];
    const uint low = (quad < 2) ? (l & 15u) : (l >> 4);
    const uint v = low | (((hi[i] >> (2 * quad)) & 3u) << 4);
    const float d = float(*(device const half *)(b + 208));
    const float sc = float(((device const char *)(b + 192))[k / 16]);
    out[ulong(row) * p.n + j] = d * sc * (float(int(v)) - 32.0f);
}

static inline float embed_half(device const uchar *p) { return float(*(device const half *)p); }
struct EmQ4_0 { static float at(device const uchar *r, uint j) {
    device const uchar *b = r + ulong(j / 32) * 18; const uint i = j % 32;
    return embed_half(b) * (float((b[2 + i % 16] >> (4 * (i / 16))) & 15) - 8.0f);
} };
struct EmQ8_0 { static float at(device const uchar *r, uint j) {
    device const uchar *b = r + ulong(j / 32) * 34;
    return embed_half(b) * float(((device const char *)(b + 2))[j % 32]);
} };
struct EmQ4_K { static float at(device const uchar *r, uint j) {
    device const uchar *b = r + ulong(j / 256) * 144, *sc = b + 4;
    const uint k = j % 256, s = k / 32;
    const uint ls = s < 4 ? (sc[s] & 63) : ((sc[s + 4] & 15) | ((sc[s - 4] >> 6) << 4));
    const uint lm = s < 4 ? (sc[s + 4] & 63) : ((sc[s + 4] >> 4) | ((sc[s] >> 6) << 4));
    const uint q = (b[16 + 32 * (s / 2) + k % 32] >> (4 * (s & 1))) & 15;
    return embed_half(b) * float(ls) * float(q) - embed_half(b + 2) * float(lm);
} };
struct EmF16 { static float at(device const uchar *r, uint j) { return embed_half(r + 2 * ulong(j)); } };
struct EmBF16 { static float at(device const uchar *r, uint j) { return as_type<float>(uint(((device const ushort *)r)[j]) << 16); } };
template <typename Q>
kernel void embed(device const uint *token [[buffer(0)]], device const uchar *weight [[buffer(1)]],
                  device float *out [[buffer(2)]], constant VecParams &p [[buffer(3)]],
                  uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= p.n || gid.y >= p.n_rows) return;
    out[ulong(gid.y) * p.n + gid.x] = Q::at(weight + ulong(token[gid.y]) * p.row_bytes, gid.x);
}
#define EMBED(NAME, Q) \
    template [[host_name("embed_" NAME)]] kernel void embed<Q>(device const uint *, \
        device const uchar *, device float *, constant VecParams &, uint2);
EMBED("q4_0", EmQ4_0)
EMBED("q4_K", EmQ4_K)
EMBED("q8_0", EmQ8_0)
EMBED("f16", EmF16)
EMBED("bf16", EmBF16)
#undef EMBED

kernel void rms_norm(device const float *x [[buffer(0)]], device const float *w [[buffer(1)]],
                     device float *out [[buffer(2)]], constant NormParams &p [[buffer(3)]],
                     uint row [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                     uint nt [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8];
    const uint n4 = p.n_embd >> 2;
    device const float4 *xr = (device const float4 *)(x + ulong(row) * p.n_embd);
    device const float4 *wr = (device const float4 *)w;
    device float4 *o = (device float4 *)(out + ulong(row) * p.n_embd);

    if (n4 == 768 && nt == 256) {
        const float4 v0 = xr[t], v1 = xr[t + 256], v2 = xr[t + 512];
        float sum = simd_sum(dot(v0, v0) + dot(v1, v1) + dot(v2, v2));
        if (lane == 0) part[sg] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float s = simd_sum(lane < 8 ? part[lane] : 0.0f);
            if (lane == 0) part[0] = rsqrt(s / 3072.0f + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = part[0];
        o[t]       = v0 * inv * wr[t];
        o[t + 256] = v1 * inv * wr[t + 256];
        o[t + 512] = v2 * inv * wr[t + 512];
        return;
    }

    float4 reg[4];
    float sum = 0.0f;
    uint k = 0;
    for (uint i = t; i < n4; i += nt, k++) {
        float4 v = xr[i];
        if (k < 4) reg[k] = v;
        sum += dot(v, v);
    }
    sum = simd_sum(sum);
    if (lane == 0) part[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float s = simd_sum(lane < (nt + 31) / 32 ? part[lane] : 0.0f);
        if (lane == 0) part[0] = rsqrt(s / float(p.n_embd) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = part[0];
    k = 0;
    for (uint i = t; i < n4; i += nt, k++) {
        float4 v = (k < 4) ? reg[k] : xr[i];
        o[i] = v * inv * wr[i];
    }
}

kernel void add_rms_norm(device float *x [[buffer(0)]], device const float *res [[buffer(1)]],
                         device const float *w [[buffer(2)]], device float *out [[buffer(3)]],
                         constant NormParams &p [[buffer(4)]],
                         uint row [[threadgroup_position_in_grid]], uint t [[thread_position_in_threadgroup]],
                         uint nt [[threads_per_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float part[8];
    const uint n4 = p.n_embd >> 2;
    device float4 *xr = (device float4 *)(x + ulong(row) * p.n_embd);
    device const float4 *rr = (device const float4 *)(res + ulong(row) * p.n_embd);
    device const float4 *wr = (device const float4 *)w;
    device float4 *o = (device float4 *)(out + ulong(row) * p.n_embd);

    if (n4 == 768 && nt == 256) {
        const float4 v0 = xr[t] + rr[t];
        const float4 v1 = xr[t + 256] + rr[t + 256];
        const float4 v2 = xr[t + 512] + rr[t + 512];
        xr[t] = v0; xr[t + 256] = v1; xr[t + 512] = v2;
        float sum = simd_sum(dot(v0, v0) + dot(v1, v1) + dot(v2, v2));
        if (lane == 0) part[sg] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0) {
            float s = simd_sum(lane < 8 ? part[lane] : 0.0f);
            if (lane == 0) part[0] = rsqrt(s / 3072.0f + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = part[0];
        o[t]       = v0 * inv * wr[t];
        o[t + 256] = v1 * inv * wr[t + 256];
        o[t + 512] = v2 * inv * wr[t + 512];
        return;
    }

    float4 reg[4];
    float sum = 0.0f;
    uint k = 0;
    for (uint i = t; i < n4; i += nt, k++) {
        float4 v = xr[i] + rr[i];
        xr[i] = v;
        if (k < 4) reg[k] = v;
        sum += dot(v, v);
    }
    sum = simd_sum(sum);
    if (lane == 0) part[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float s = simd_sum(lane < (nt + 31) / 32 ? part[lane] : 0.0f);
        if (lane == 0) part[0] = rsqrt(s / float(p.n_embd) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = part[0];
    k = 0;
    for (uint i = t; i < n4; i += nt, k++) {
        float4 v = (k < 4) ? reg[k] : xr[i];
        o[i] = v * inv * wr[i];
    }
}

static inline float2 np_cos_sin(float x) {
    float q = rint(x * 0x1.45f306p-1f);
    float r = fma(q, -0x1.921fb0p+00f, x);
    r = fma(q, -0x1.5110b4p-22f, r);
    r = fma(q, -0x1.846988p-48f, r);
    float r2 = r * r;
    float cp = fma(0x1.98e616p-16f, r2, -0x1.6c06dcp-10f);
    cp = fma(cp, r2, 0x1.55553cp-05f);
    cp = fma(cp, r2, -0x1.000000p-01f);
    cp = fma(cp, r2, 0x1.000000p+00f);
    float sp = fma(0x1.7d3bbcp-19f, r2, -0x1.a06bbap-13f);
    sp = fma(sp, r2, 0x1.11119ap-07f);
    sp = fma(sp, r2, -0x1.555556p-03f);
    sp = fma(sp, r2, 0.0f);
    sp = fma(sp, r, r);
    int iq = int(rint(q));
    int ic = iq + 1;
    float s = (iq & 1) == 0 ? sp : cp;
    float c = (ic & 1) == 0 ? sp : cp;
    if ((iq & 2) == 2) s = 0.0f - s;
    if ((ic & 2) == 2) c = 0.0f - c;
    return float2(c, s);
}

static inline float2 rot_pair(float a, float b, float f, uint pos) {
    float2 cs = np_cos_sin(float(pos) * f);
    float c = cs.x, s = cs.y;
    float ac = fma(a, c, 0.0f), bs = fma(b, s, 0.0f), as = fma(a, s, 0.0f), bc = fma(b, c, 0.0f);
    return float2(ac - bs, as + bc);
}

template <bool SPLIT>
kernel void rope_q(device const float *q_in [[buffer(0)]], device float *q_out [[buffer(1)]],
                   device const float *inv_freq [[buffer(2)]], device const uint *pos [[buffer(3)]],
                   constant RopeParams &p [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
    const uint half_d = p.head_dim >> 1;
    if (gid.x >= p.n_heads * half_d || gid.y >= p.n_rows) return;
    const uint h = gid.x / half_d, i = gid.x % half_d;
    if (!SPLIT) {
        const ulong at = (ulong(gid.y) * p.n_heads + h) * half_d + i;
        const float2 v = ((device const float2 *)q_in)[at];
        ((device float2 *)q_out)[at] = rot_pair(v.x, v.y, inv_freq[i], pos[gid.y]);
    } else {
        const ulong at = (ulong(gid.y) * p.n_heads + h) * p.head_dim + i;
        const float2 r = rot_pair(q_in[at], q_in[at + half_d], inv_freq[i], pos[gid.y]);
        q_out[at] = r.x;
        q_out[at + half_d] = r.y;
    }
}

template <bool SPLIT>
kernel void kv_store(device const float *k [[buffer(0)]], device const float *v [[buffer(1)]],
                     device half *k_cache [[buffer(2)]], device half *v_cache [[buffer(3)]],
                     device const float *inv_freq [[buffer(4)]], device const uint *pos [[buffer(5)]],
                     device const uint *row_base [[buffer(6)]], constant RopeParams &p [[buffer(7)]],
                     uint2 gid [[thread_position_in_grid]]) {
    const uint half_d = p.head_dim >> 1;
    if (gid.x >= p.n_heads * half_d || gid.y >= p.n_rows) return;
    const uint g = gid.x / half_d, i = gid.x % half_d;
    if (!SPLIT) {
        const ulong src2 = (ulong(gid.y) * p.n_heads + g) * half_d + i;
        const float2 kv = ((device const float2 *)k)[src2];
        const float2 vv = ((device const float2 *)v)[src2];
        const float2 r = rot_pair(kv.x, kv.y, inv_freq[i], pos[gid.y]);
        const ulong dst2 = (ulong(row_base[gid.y]) + ulong(g) * p.head_stride) / 2 + i;
        ((device half2 *)k_cache)[dst2] = half2(half(r.x), half(r.y));
        ((device half2 *)v_cache)[dst2] = half2(half(vv.x), half(vv.y));
    } else {
        const ulong src = (ulong(gid.y) * p.n_heads + g) * p.head_dim + i;
        const float2 r = rot_pair(k[src], k[src + half_d], inv_freq[i], pos[gid.y]);
        const ulong dst = ulong(row_base[gid.y]) + ulong(g) * p.head_stride + i;
        k_cache[dst] = half(r.x);
        k_cache[dst + half_d] = half(r.y);
        v_cache[dst] = half(v[src]);
        v_cache[dst + half_d] = half(v[src + half_d]);
    }
}

#define ROPE_KERNELS(SUFFIX, SPLIT) \
    template [[host_name("rope_q" SUFFIX)]] kernel void rope_q<SPLIT>(device const float *, \
        device float *, device const float *, device const uint *, constant RopeParams &, uint2); \
    template [[host_name("kv_store" SUFFIX)]] kernel void kv_store<SPLIT>(device const float *, \
        device const float *, device half *, device half *, device const float *, \
        device const uint *, device const uint *, constant RopeParams &, uint2);
ROPE_KERNELS("", false)
ROPE_KERNELS("_split", true)
#undef ROPE_KERNELS

kernel void swiglu(device const float4 *gate [[buffer(0)]], device const float4 *up [[buffer(1)]],
                   device float4 *out [[buffer(2)]], constant VecParams &p [[buffer(3)]],
                   uint i [[thread_position_in_grid]]) {
    if (i >= (p.n >> 2)) return;
    const float4 g = gate[i];
    out[i] = (g / (1.0f + exp2(-g * OM_LOG2E))) * up[i];
}

kernel void add(device const float4 *a [[buffer(0)]], device const float4 *b [[buffer(1)]], device float4 *out [[buffer(2)]],
                constant VecParams &p [[buffer(3)]], uint i [[thread_position_in_grid]]) {
    if (i < (p.n >> 2)) out[i] = a[i] + b[i];
}

static inline void better(thread float &bv, thread uint &bi, float v, uint i) {
    if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
}

kernel void argmax(device const float4 *logits [[buffer(0)]], device uint *token [[buffer(1)]],
                   constant VecParams &p [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                   uint t [[thread_position_in_threadgroup]], uint nt [[threads_per_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float pv[32];
    threadgroup uint pi[32];
    const uint n4 = p.n >> 2;
    device const float4 *z = logits + ulong(row) * n4;
    float bv = -FLT_MAX;
    uint bi = 0xFFFFFFFFu;
    for (uint i = t; i < n4; i += nt) {
        const float4 v = z[i];
        const uint base = i << 2;
        better(bv, bi, v.x, base);
        better(bv, bi, v.y, base + 1);
        better(bv, bi, v.z, base + 2);
        better(bv, bi, v.w, base + 3);
    }
    for (ushort o = 16; o > 0; o >>= 1) better(bv, bi, simd_shuffle_down(bv, o), simd_shuffle_down(bi, o));
    if (lane == 0) { pv[sg] = bv; pi[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        const bool live = lane < ((nt + 31) >> 5);
        bv = live ? pv[lane] : -FLT_MAX;
        bi = live ? pi[lane] : 0xFFFFFFFFu;
        for (ushort o = 16; o > 0; o >>= 1) better(bv, bi, simd_shuffle_down(bv, o), simd_shuffle_down(bi, o));
        if (lane == 0) token[row] = bi;
    }
}
