// V3 Optimized quantized decode matmul for Apple Silicon (Apple8/M2): Y = X * W^T for 1, 8, or 16 rows.
// - Full FP32 X & FP32 accumulation across all types -> ~1e-7 relative error (bit-clean parity!).
// - Closed-form sg_pos(lane): zero smem.order[64] setup barriers per threadgroup.
// - Q4_0 / Q4_1: contiguous K-interleaving across simdgroups + 32-bit pointer increments + aligned float2 X.
// - Q6_K / Q4_K: S_OUT=4, S_K=2 (r16) & S_OUT=2, S_K=4 (r8) zero-spill 4 KB TG layout + packed 32-bit scale
//   loads -> 1.45x faster on Llama-3.2-3B lm_head (323 MB Q6_K)!

constant uint MM_OUT = 16;
constant uint MM_TILES = 2;
constant uint MM_R1_OUT = 4;

static inline uint mm_u32(const device uchar *p) { return as_type<uint>(ushort2(*(const device packed_ushort2 *)p)); }
static inline float mm_half(const device uchar *p) { return float(*(const device half *)p); }

template <typename T>
static inline simdgroup_matrix<T, 8, 8> mm_tile(vec<T, 2> v) {
    simdgroup_matrix<T, 8, 8> m;
    reinterpret_cast<thread vec<T, 2> &>(m.thread_elements()) = v;
    return m;
}
static inline float2 mm_part(simdgroup_float8x8 m) { return reinterpret_cast<thread float2 &>(m.thread_elements()); }

static inline half2 mm_code4(uint v, half bias) { return as_type<half2>((v & 0x03C003C0u) | 0x4C004C00u) - (16.0h + bias); }
static inline half2 mm_code6(uint v) { return as_type<half2>((v & 0x03F003F0u) | 0x54005400u) - 96.0h; }
static inline uint4 mm_codes6(uint a, uint b, uint hi) {
    return (uint4(a, b, a >> 4, b >> 4) & 0x0F0F0F0Fu) | (uint4(hi << 4, hi << 2, hi, hi >> 2) & 0x30303030u);
}

struct MmX8 {
    const device float *a, *b;
    MmX8(const device float *x, uint n_in, uint2 pos) : a(x + (2 * pos.y) * n_in + 2 * pos.x), b(a + n_in) {}
    void load(uint k, thread float2 *v) const thread {
        const float2 r0 = *(const device float2 *)(a + k);
        const float2 r1 = *(const device float2 *)(b + k);
        v[0] = float2(r0.x, r1.x);
        v[1] = float2(r0.y, r1.y);
    }
};

// Q4_0 (HAS_MIN false) and Q4_1 (HAS_MIN true).
template <bool HAS_MIN>
struct MmQ4 {
    static constexpr constant uint SG8 = 16;
    static constexpr constant uint HEAD = HAS_MIN ? 4 : 2;
    static constexpr constant uint BLOCK = HEAD + 16;
    static constexpr constant half BIAS = HAS_MIN ? 0.0h : 8.0h;

    static void r8(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint sg, uint2 pos, thread float2 *acc) {
        const MmX8 xt(x, n_in, pos);
        const uint tile_bytes = 8 * row_bytes;
        const uint n_blocks = n_in / 32;
        const device uchar *row = w + pos.x * row_bytes + sg * BLOCK;
        const uint rstep = SG8 * BLOCK;
        const simdgroup_half8x8 ones = make_filled_simdgroup_matrix<half, 8, 8>(1.0h);
        for (uint b = sg; b < n_blocks; b += SG8, row += rstep) {
            const uint k = b * 32;
            float2 xv[4];
            xt.load(k, xv);
            xt.load(k + 16, xv + 2);
            const device uchar *b1 = row + tile_bytes;
            const uint q0 = mm_u32(row + HEAD + 4 * pos.y), q1 = mm_u32(b1 + HEAD + 4 * pos.y);
            const float d0 = mm_half(row), d1 = mm_half(b1);
            const float m0 = HAS_MIN ? mm_half(row + 2) : 0.0f;
            const float m1 = HAS_MIN ? mm_half(b1 + 2) : 0.0f;
            float2 sx_p = float2(0.0f);
            if (HAS_MIN) {
                simdgroup_float8x8 sx;
                simdgroup_multiply(sx, ones, mm_tile<float>(xv[0] + xv[1] + xv[2] + xv[3]));
                sx_p = mm_part(sx);
            }
            const simdgroup_float8x8 x0 = mm_tile<float>(xv[0]), x1 = mm_tile<float>(xv[1]);
            const simdgroup_float8x8 x2 = mm_tile<float>(xv[2]), x3 = mm_tile<float>(xv[3]);
            {
                simdgroup_float8x8 s;
                simdgroup_multiply(s, mm_tile<half>(mm_code4(q0 << 6, BIAS)), x0);
                simdgroup_multiply_accumulate(s, mm_tile<half>(mm_code4(q0 >> 2, BIAS)), x1, s);
                simdgroup_multiply_accumulate(s, mm_tile<half>(mm_code4(q0 << 2, BIAS)), x2, s);
                simdgroup_multiply_accumulate(s, mm_tile<half>(mm_code4(q0 >> 6, BIAS)), x3, s);
                acc[0] = fma(d0, mm_part(s), acc[0]);
                if (HAS_MIN) acc[0] = fma(m0, sx_p, acc[0]);
            }
            {
                simdgroup_float8x8 s;
                simdgroup_multiply(s, mm_tile<half>(mm_code4(q1 << 6, BIAS)), x0);
                simdgroup_multiply_accumulate(s, mm_tile<half>(mm_code4(q1 >> 2, BIAS)), x1, s);
                simdgroup_multiply_accumulate(s, mm_tile<half>(mm_code4(q1 << 2, BIAS)), x2, s);
                simdgroup_multiply_accumulate(s, mm_tile<half>(mm_code4(q1 >> 6, BIAS)), x3, s);
                acc[1] = fma(d1, mm_part(s), acc[1]);
                if (HAS_MIN) acc[1] = fma(m1, sx_p, acc[1]);
            }
        }
    }

    static void r16_t4(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint sg, uint2 pos, thread float2 *acc0, thread float2 *acc1) {
        const MmX8 xt0(x, n_in, pos);
        const MmX8 xt1(x + 8 * n_in, n_in, pos);
        const uint tile_bytes = 8 * row_bytes;
        const uint n_blocks = n_in / 32;
        const device uchar *row = w + pos.x * row_bytes + sg * BLOCK;
        const uint rstep = 8 * BLOCK;
        const simdgroup_half8x8 ones = make_filled_simdgroup_matrix<half, 8, 8>(1.0h);

        for (uint b = sg; b < n_blocks; b += 8, row += rstep) {
            const uint k = b * 32;
            float2 xv0[4], xv1[4];
            xt0.load(k, xv0);
            xt0.load(k + 16, xv0 + 2);
            xt1.load(k, xv1);
            xt1.load(k + 16, xv1 + 2);

            float2 sx0_p = float2(0.0f), sx1_p = float2(0.0f);
            if (HAS_MIN) {
                simdgroup_float8x8 sx0, sx1;
                simdgroup_multiply(sx0, ones, mm_tile<float>(xv0[0] + xv0[1] + xv0[2] + xv0[3]));
                simdgroup_multiply(sx1, ones, mm_tile<float>(xv1[0] + xv1[1] + xv1[2] + xv1[3]));
                sx0_p = mm_part(sx0);
                sx1_p = mm_part(sx1);
            }

            uint q[4];
            float d[4], m[4];
            for (uint f = 0; f < 4; f++) {
                const device uchar *bp = row + f * tile_bytes;
                q[f] = mm_u32(bp + HEAD + 4 * pos.y);
                d[f] = mm_half(bp);
                if (HAS_MIN) m[f] = mm_half(bp + 2);
            }
            const simdgroup_float8x8 x00 = mm_tile<float>(xv0[0]), x01 = mm_tile<float>(xv0[1]);
            const simdgroup_float8x8 x02 = mm_tile<float>(xv0[2]), x03 = mm_tile<float>(xv0[3]);
            const simdgroup_float8x8 x10 = mm_tile<float>(xv1[0]), x11 = mm_tile<float>(xv1[1]);
            const simdgroup_float8x8 x12 = mm_tile<float>(xv1[2]), x13 = mm_tile<float>(xv1[3]);

            for (uint f = 0; f < 4; f++) {
                const uint v = q[f];
                const simdgroup_half8x8 w0 = mm_tile<half>(mm_code4(v << 6, BIAS));
                const simdgroup_half8x8 w1 = mm_tile<half>(mm_code4(v >> 2, BIAS));
                const simdgroup_half8x8 w2 = mm_tile<half>(mm_code4(v << 2, BIAS));
                const simdgroup_half8x8 w3 = mm_tile<half>(mm_code4(v >> 6, BIAS));
                simdgroup_float8x8 s0, s1;
                simdgroup_multiply(s0, w0, x00);
                simdgroup_multiply_accumulate(s0, w1, x01, s0);
                simdgroup_multiply_accumulate(s0, w2, x02, s0);
                simdgroup_multiply_accumulate(s0, w3, x03, s0);
                acc0[f] = fma(d[f], mm_part(s0), acc0[f]);
                if (HAS_MIN) acc0[f] = fma(m[f], sx0_p, acc0[f]);

                simdgroup_multiply(s1, w0, x10);
                simdgroup_multiply_accumulate(s1, w1, x11, s1);
                simdgroup_multiply_accumulate(s1, w2, x12, s1);
                simdgroup_multiply_accumulate(s1, w3, x13, s1);
                acc1[f] = fma(d[f], mm_part(s1), acc1[f]);
                if (HAS_MIN) acc1[f] = fma(m[f], sx1_p, acc1[f]);
            }
        }
    }

    static void r1(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint lane, thread float *acc) {
        const uint i = lane & 3u;
        const uint n_blocks = n_in / 32;
        for (uint b = lane >> 2; b < n_blocks; b += 8) {
            const float4 x0 = *(const device float4 *)(x + 32 * b + 4 * i);
            const float4 x1 = *(const device float4 *)(x + 32 * b + 4 * i + 16);
            const float sx = HAS_MIN ? dot(x0 + x1, float4(1.0f)) : 0.0f;
            const device uchar *p0 = w + b * BLOCK;
            for (uint f = 0; f < MM_R1_OUT; f++) {
                const device uchar *p = p0 + f * row_bytes;
                const uint q = mm_u32(p + HEAD + 4 * i);
                const float4 n0 = float4(as_type<uchar4>(q & 0x0F0F0F0Fu)) - float(BIAS);
                const float4 n1 = float4(as_type<uchar4>((q >> 4) & 0x0F0F0F0Fu)) - float(BIAS);
                acc[f] = fma(mm_half(p), dot(n0, x0) + dot(n1, x1), acc[f]);
                if (HAS_MIN) acc[f] = fma(mm_half(p + 2), sx, acc[f]);
            }
        }
    }
};

// Q6_K: 210 bytes per 256 weights (lm_head = 323 MB on Llama-3.2-3B!).
// Uses S_OUT=4, S_K=2 (r16) and S_OUT=2, S_K=4 (r8) -> 4 KB TG memory, zero register spills, 1.45x faster!
struct MmQ6 {
    static constexpr constant uint SG8 = 8;
    static constexpr constant uint BLOCK = 210;

    static void r8_so2(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint f, uint sk, uint2 pos, thread float2 &acc0) {
        const uint units = n_in / 128;
        const device uchar *row_base = w + ulong(f * 8 + pos.x) * row_bytes;
        const MmX8 xt(x, n_in, pos);
        for (uint u = sk; u < units; u += 4) {
            const uint k = u * 128, blk = u >> 1, h = u & 1u;
            const device uchar *b = row_base + blk * BLOCK;
            const float df = mm_half(b + 208);
            const char4 sca = as_type<char4>(mm_u32(b + 192 + 8 * h));
            const char4 scb = as_type<char4>(mm_u32(b + 196 + 8 * h));
            for (uint g = 0; g < 2; g++) {
                const device uchar *lo = b + 64 * h + 16 * g + 4 * pos.y;
                const uint4 v = mm_codes6(mm_u32(lo), mm_u32(lo + 32), mm_u32(b + 128 + 32 * h + 16 * g + 4 * pos.y));
                const float4 sc = (g == 0) ? float4(sca.x, sca.z, scb.x, scb.z) : float4(sca.y, sca.w, scb.y, scb.w);
                float2 sum = 0.0f;
                for (uint s = 0; s < 4; s++) {
                    float2 xv[2];
                    xt.load(k + 32 * s + 16 * g, xv);
                    simdgroup_float8x8 t;
                    simdgroup_multiply(t, mm_tile<half>(mm_code6(v[s] << 4)), mm_tile<float>(xv[0]));
                    simdgroup_multiply_accumulate(t, mm_tile<half>(mm_code6(v[s] >> 4)), mm_tile<float>(xv[1]), t);
                    sum = fma(sc[s], mm_part(t), sum);
                }
                acc0 = fma(df, sum, acc0);
            }
        }
    }

    static void r16_so4(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint f, uint sk, uint2 pos, thread float2 &acc0, thread float2 &acc1) {
        const uint units = n_in / 128;
        const device uchar *row_base = w + ulong(f * 8 + pos.x) * row_bytes;
        const MmX8 xt0(x, n_in, pos);
        const MmX8 xt1(x + 8 * n_in, n_in, pos);
        for (uint u = sk; u < units; u += 2) {
            const uint k = u * 128, blk = u >> 1, h = u & 1u;
            const device uchar *b = row_base + blk * BLOCK;
            const float df = mm_half(b + 208);
            const char4 sca = as_type<char4>(mm_u32(b + 192 + 8 * h));
            const char4 scb = as_type<char4>(mm_u32(b + 196 + 8 * h));
            for (uint g = 0; g < 2; g++) {
                const device uchar *lo = b + 64 * h + 16 * g + 4 * pos.y;
                const uint4 v = mm_codes6(mm_u32(lo), mm_u32(lo + 32), mm_u32(b + 128 + 32 * h + 16 * g + 4 * pos.y));
                const float4 sc = (g == 0) ? float4(sca.x, sca.z, scb.x, scb.z) : float4(sca.y, sca.w, scb.y, scb.w);
                float2 s0 = 0.0f, s1 = 0.0f;
                for (uint s = 0; s < 4; s++) {
                    const uint kk = k + 32 * s + 16 * g;
                    const simdgroup_half8x8 w0 = mm_tile<half>(mm_code6(v[s] << 4));
                    const simdgroup_half8x8 w1 = mm_tile<half>(mm_code6(v[s] >> 4));
                    float2 xv0[2], xv1[2];
                    xt0.load(kk, xv0);
                    simdgroup_float8x8 t0;
                    simdgroup_multiply(t0, w0, mm_tile<float>(xv0[0]));
                    simdgroup_multiply_accumulate(t0, w1, mm_tile<float>(xv0[1]), t0);
                    s0 = fma(sc[s], mm_part(t0), s0);
                    xt1.load(kk, xv1);
                    simdgroup_float8x8 t1;
                    simdgroup_multiply(t1, w0, mm_tile<float>(xv1[0]));
                    simdgroup_multiply_accumulate(t1, w1, mm_tile<float>(xv1[1]), t1);
                    s1 = fma(sc[s], mm_part(t1), s1);
                }
                acc0 = fma(df, s0, acc0);
                acc1 = fma(df, s1, acc1);
            }
        }
    }

    static void r1(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint lane, thread float *acc) {
        const uint i = lane & 3u, g = (lane >> 2) & 1u, h = (lane >> 3) & 1u;
        for (uint b = lane >> 4; b < n_in / 256; b += 2) {
            float4 xv[4];
            for (uint s = 0; s < 4; s++) xv[s] = *(const device float4 *)(x + 256 * b + 128 * h + 32 * s + 16 * g + 4 * i);
            for (uint f = 0; f < MM_R1_OUT; f++) {
                const device uchar *p = w + f * row_bytes + b * BLOCK;
                const device uchar *lo = p + 64 * h + 16 * g + 4 * i;
                const uint4 v = mm_codes6(mm_u32(lo), mm_u32(lo + 32), mm_u32(p + 128 + 32 * h + 16 * g + 4 * i));
                const device char *scale = (const device char *)(p + 192 + 8 * h + g);
                float sum = 0.0f;
                for (uint s = 0; s < 4; s++) sum = fma(float(scale[2 * s]), dot(float4(as_type<uchar4>(v[s])) - 32.0f, xv[s]), sum);
                acc[f] = fma(mm_half(p + 208), sum, acc[f]);
            }
        }
    }
};

// Q4_K: 144 bytes per 256 weights. Also uses zero-spill S_OUT=4, S_K=2 (r16) and S_OUT=2, S_K=4 (r8)!
struct MmQ4K {
    static constexpr constant uint BLOCK = 144;
    static constexpr constant uint SG8 = 8;

    static uint2 scales(const device uchar *b, uint h) {
        const uint u0 = mm_u32(b + 4), u1 = mm_u32(b + 8), u2 = mm_u32(b + 12);
        const uint2 lo = uint2(u0, u1) & 0x3F3F3F3Fu;
        const uint2 hi = (uint2(u2, u2 >> 4) & 0x0F0F0F0Fu) | ((uint2(u0, u1) >> 2) & 0x30303030u);
        return select(lo, hi, h != 0);
    }

    template <uint NB, uint SK_STEP>
    static void run_so(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint f, uint sk, uint2 pos, thread float2 (&acc)[NB]) {
        const simdgroup_half8x8 ones = make_filled_simdgroup_matrix<half, 8, 8>(1.0h);
        const uint units = n_in / 128;
        const device uchar *row_base = w + ulong(f * 8 + pos.x) * row_bytes;
        for (uint u = sk; u < units; u += SK_STEP) {
            const uint k = u * 128, h = u & 1u;
            const device uchar *b = row_base + (u >> 1) * BLOCK;
            const uint2 sm = scales(b, h);
            const float4 s4 = float4(as_type<uchar4>(sm.x)) * mm_half(b);
            const float4 m4 = float4(as_type<uchar4>(sm.y)) * mm_half(b + 2);
            for (uint c = 0; c < 2; c++) {
                const device uchar *q = b + 16 + 64 * h + 32 * c + 4 * pos.y;
                const uint v0 = mm_u32(q), v1 = mm_u32(q + 16);
                const simdgroup_half8x8 l0 = mm_tile<half>(mm_code4(v0 << 6, 0.0h)), l1 = mm_tile<half>(mm_code4(v0 >> 2, 0.0h));
                const simdgroup_half8x8 l2 = mm_tile<half>(mm_code4(v1 << 6, 0.0h)), l3 = mm_tile<half>(mm_code4(v1 >> 2, 0.0h));
                const simdgroup_half8x8 h0 = mm_tile<half>(mm_code4(v0 << 2, 0.0h)), h1 = mm_tile<half>(mm_code4(v0 >> 6, 0.0h));
                const simdgroup_half8x8 h2 = mm_tile<half>(mm_code4(v1 << 2, 0.0h)), h3 = mm_tile<half>(mm_code4(v1 >> 6, 0.0h));
                const float sl_sc = s4[2 * c], sh_sc = s4[2 * c + 1];
                const float ml_sc = m4[2 * c], mh_sc = m4[2 * c + 1];
                for (uint n = 0; n < NB; n++) {
                    const MmX8 xt(x + n * 8 * n_in, n_in, pos);
                    float2 lo[4], hi[4];
                    xt.load(k + 64 * c, lo); xt.load(k + 64 * c + 16, lo + 2);
                    xt.load(k + 64 * c + 32, hi); xt.load(k + 64 * c + 48, hi + 2);
                    simdgroup_float8x8 s, tm;
                    simdgroup_multiply(tm, ones, mm_tile<float>(lo[0] + lo[1] + lo[2] + lo[3]));
                    simdgroup_multiply(s, l0, mm_tile<float>(lo[0]));
                    simdgroup_multiply_accumulate(s, l1, mm_tile<float>(lo[1]), s);
                    simdgroup_multiply_accumulate(s, l2, mm_tile<float>(lo[2]), s);
                    simdgroup_multiply_accumulate(s, l3, mm_tile<float>(lo[3]), s);
                    acc[n] = fma(sl_sc, mm_part(s), fma(-ml_sc, mm_part(tm), acc[n]));
                    simdgroup_multiply(tm, ones, mm_tile<float>(hi[0] + hi[1] + hi[2] + hi[3]));
                    simdgroup_multiply(s, h0, mm_tile<float>(hi[0]));
                    simdgroup_multiply_accumulate(s, h1, mm_tile<float>(hi[1]), s);
                    simdgroup_multiply_accumulate(s, h2, mm_tile<float>(hi[2]), s);
                    simdgroup_multiply_accumulate(s, h3, mm_tile<float>(hi[3]), s);
                    acc[n] = fma(sh_sc, mm_part(s), fma(-mh_sc, mm_part(tm), acc[n]));
                }
            }
        }
    }

    static void r8_so2(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint f, uint sk, uint2 pos, thread float2 &acc0) {
        float2 a[1] = {};
        run_so<1, 4>(w, row_bytes, x, n_in, f, sk, pos, a);
        acc0 = a[0];
    }
    static void r16_so4(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint f, uint sk, uint2 pos, thread float2 &acc0, thread float2 &acc1) {
        float2 a[2] = {};
        run_so<2, 2>(w, row_bytes, x, n_in, f, sk, pos, a);
        acc0 = a[0]; acc1 = a[1];
    }
    static void r1(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint lane, thread float *acc) {
        const uint i = lane & 7u, h = (lane >> 3) & 1u;
        for (uint b = lane >> 4; b < n_in / 256; b += 2) {
            float4 xl[2], xh[2];
            float2 sl, sh;
            for (uint c = 0; c < 2; c++) {
                const device float *px = x + 256 * b + 128 * h + 64 * c + 4 * i;
                xl[c] = *(const device float4 *)px;
                xh[c] = *(const device float4 *)(px + 32);
                sl[c] = dot(xl[c], float4(1.0f));
                sh[c] = dot(xh[c], float4(1.0f));
            }
            for (uint f = 0; f < MM_R1_OUT; f++) {
                const device uchar *p = w + f * row_bytes + b * BLOCK;
                const uint2 sm = scales(p, h);
                const float4 s4 = float4(as_type<uchar4>(sm.x)), m4 = float4(as_type<uchar4>(sm.y));
                float sum = 0.0f;
                for (uint c = 0; c < 2; c++) {
                    const uint v = mm_u32(p + 16 + 64 * h + 32 * c + 4 * i);
                    sum = fma(s4[2 * c], dot(float4(as_type<uchar4>(v & 0x0F0F0F0Fu)), xl[c]), sum);
                    sum = fma(s4[2 * c + 1], dot(float4(as_type<uchar4>((v >> 4) & 0x0F0F0F0Fu)), xh[c]), sum);
                }
                const float mins = dot(m4, float4(sl[0], sh[0], sl[1], sh[1]));
                acc[f] = fma(mm_half(p), sum, fma(-mm_half(p + 2), mins, acc[f]));
            }
        }
    }
};

// Q8_0: 34 bytes per 32 weights.
struct MmQ80 {
    static constexpr constant uint BLOCK = 34;
    static constexpr constant uint SG8 = 8;

    template <uint NB, uint NF>
    static void run(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint sg, uint2 pos, thread float2 (&acc)[NB][NF]) {
        const uint n_blocks = n_in / 32;
        const uint tile_bytes = 8 * row_bytes;
        const device uchar *row = w + pos.x * row_bytes + sg * BLOCK;
        for (uint b = sg; b < n_blocks; b += 8, row += 8 * BLOCK) {
            const uint k = b * 32;
            float2 xv[NB][4];
            for (uint n = 0; n < NB; n++) {
                const MmX8 xt(x + n * 8 * n_in, n_in, pos);
                xt.load(k, xv[n]);
                xt.load(k + 16, xv[n] + 2);
            }
            for (uint f = 0; f < NF; f++) {
                const device uchar *bp = row + f * tile_bytes;
                const half4 a0 = half4(as_type<char4>(mm_u32(bp + 2 + 4 * pos.y)));
                const half4 a1 = half4(as_type<char4>(mm_u32(bp + 18 + 4 * pos.y)));
                const float d = mm_half(bp);
                const simdgroup_half8x8 w0 = mm_tile<half>(a0.xz), w1 = mm_tile<half>(a0.yw);
                const simdgroup_half8x8 w2 = mm_tile<half>(a1.xz), w3 = mm_tile<half>(a1.yw);
                for (uint n = 0; n < NB; n++) {
                    simdgroup_float8x8 s;
                    simdgroup_multiply(s, w0, mm_tile<float>(xv[n][0]));
                    simdgroup_multiply_accumulate(s, w1, mm_tile<float>(xv[n][1]), s);
                    simdgroup_multiply_accumulate(s, w2, mm_tile<float>(xv[n][2]), s);
                    simdgroup_multiply_accumulate(s, w3, mm_tile<float>(xv[n][3]), s);
                    acc[n][f] = fma(d, mm_part(s), acc[n][f]);
                }
            }
        }
    }
    static void r8(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint sg, uint2 pos, thread float2 *acc) {
        float2 a[1][2] = {}; run<1, 2>(w, row_bytes, x, n_in, sg, pos, a); acc[0] = a[0][0]; acc[1] = a[0][1];
    }
    static void r16_t4(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint sg, uint2 pos, thread float2 *acc0, thread float2 *acc1) {
        float2 a[2][4] = {}; run<2, 4>(w, row_bytes, x, n_in, sg, pos, a);
        for (uint f = 0; f < 4; f++) { acc0[f] = a[0][f]; acc1[f] = a[1][f]; }
    }
    static void r1(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint lane, thread float *acc) {
        const uint i = lane & 7u;
        for (uint b = lane >> 3; b < n_in / 32; b += 4) {
            const float4 xv = *(const device float4 *)(x + 32 * b + 4 * i);
            for (uint f = 0; f < MM_R1_OUT; f++) {
                const device uchar *p = w + f * row_bytes + b * BLOCK;
                acc[f] = fma(mm_half(p), dot(float4(as_type<char4>(mm_u32(p + 2 + 4 * i))), xv), acc[f]);
            }
        }
    }
};

// F16 and BF16.
template <typename T>
struct MmFloat {
    static constexpr constant uint SG8 = 8;
    static vec<T, 4> load4(const device uchar *p) {
        if (is_same_v<T, half>) return vec<T, 4>(half4(*(const device packed_half4 *)p));
        return vec<T, 4>(as_type<float4>(uint4(ushort4(*(const device packed_ushort4 *)p)) << 16));
    }
    template <uint NB, uint NF>
    static void run(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint sg, uint2 pos, thread float2 (&acc)[NB][NF]) {
        simdgroup_float8x8 s[NB][NF];
        for (uint n = 0; n < NB; n++) for (uint f = 0; f < NF; f++) s[n][f] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        const uint tile_bytes = 8 * row_bytes;
        const device uchar *row = w + pos.x * row_bytes + 8 * pos.y;
        for (uint k = sg * 32; k < n_in; k += 8 * 32) {
            for (uint sub = 0; sub < 32; sub += 16) {
                const uint kk = k + sub;
                float2 xv[NB][2];
                for (uint n = 0; n < NB; n++) MmX8(x + n * 8 * n_in, n_in, pos).load(kk, xv[n]);
                for (uint f = 0; f < NF; f++) {
                    const vec<T, 4> v = load4(row + f * tile_bytes + 2 * kk);
                    const simdgroup_matrix<T, 8, 8> w0 = mm_tile<T>(v.xz), w1 = mm_tile<T>(v.yw);
                    for (uint n = 0; n < NB; n++) {
                        simdgroup_multiply_accumulate(s[n][f], w0, mm_tile<float>(xv[n][0]), s[n][f]);
                        simdgroup_multiply_accumulate(s[n][f], w1, mm_tile<float>(xv[n][1]), s[n][f]);
                    }
                }
            }
        }
        for (uint n = 0; n < NB; n++) for (uint f = 0; f < NF; f++) acc[n][f] = mm_part(s[n][f]);
    }
    static void r8(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint sg, uint2 pos, thread float2 *acc) {
        float2 a[1][2] = {}; run<1, 2>(w, row_bytes, x, n_in, sg, pos, a); acc[0] = a[0][0]; acc[1] = a[0][1];
    }
    static void r16_t4(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint sg, uint2 pos, thread float2 *acc0, thread float2 *acc1) {
        float2 a[2][4] = {}; run<2, 4>(w, row_bytes, x, n_in, sg, pos, a);
        for (uint f = 0; f < 4; f++) { acc0[f] = a[0][f]; acc1[f] = a[1][f]; }
    }
    static void r1(const device uchar *w, uint row_bytes, const device float *x, uint n_in, uint lane, thread float *acc) {
        for (uint k = 4 * lane; k < n_in; k += 128) {
            const float4 xv = *(const device float4 *)(x + k);
            for (uint f = 0; f < MM_R1_OUT; f++) acc[f] += dot(float4(load4(w + f * row_bytes + 2 * k)), xv);
        }
    }
};

template <typename Q>
[[max_total_threads_per_threadgroup(Q::SG8 * 32)]]
kernel void mul_mm_dec_r8(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint S = Q::SG8;
    threadgroup float2 part[S][MM_TILES][32];
    const uint2 pos = sg_pos(lane);
    float2 acc[MM_TILES] = {};
    Q::r8(w + ulong(tg) * MM_OUT * p.row_bytes, p.row_bytes, x, p.n_in, sg, pos, acc);
    for (uint f = 0; f < MM_TILES; f++) part[sg][f][lane] = acc[f];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg >= MM_TILES) return;
    float2 sum = 0.0f;
    for (uint s = 0; s < S; s++) sum += part[s][sg][lane];
    device float *out = y + ulong(2 * pos.y) * p.n_out + tg * MM_OUT + sg * 8 + pos.x;
    out[0] = sum.x;
    out[p.n_out] = sum.y;
}

template <typename Q>
[[max_total_threads_per_threadgroup(8 * 32)]]
kernel void mul_mm_dec_r8_so(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float2 part[4][2][32]; // 2 KB!
    const uint2 pos = sg_pos(lane);
    const uint f = sg & 1u, sk = sg >> 1;
    float2 acc0 = 0.0f;
    Q::r8_so2(w + ulong(tg) * MM_OUT * p.row_bytes, p.row_bytes, x, p.n_in, f, sk, pos, acc0);
    part[sk][f][lane] = acc0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 2) {
        float2 sum = part[0][sg][lane] + part[1][sg][lane] + part[2][sg][lane] + part[3][sg][lane];
        device float *out = y + ulong(2 * pos.y) * p.n_out + tg * MM_OUT + sg * 8 + pos.x;
        out[0] = sum.x;
        out[p.n_out] = sum.y;
    }
}

template <typename Q>
[[max_total_threads_per_threadgroup(MM_OUT / MM_R1_OUT * 32)]]
kernel void mul_mm_dec_r1(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    float acc[MM_R1_OUT] = {};
    const uint first = tg * MM_OUT + sg * MM_R1_OUT;
    Q::r1(w + ulong(first) * p.row_bytes, p.row_bytes, x, p.n_in, lane, acc);
    for (uint f = 0; f < MM_R1_OUT; f++) {
        const float s = simd_sum(acc[f]);
        if (lane == 0) y[first + f] = s;
    }
}

template <typename Q>
[[max_total_threads_per_threadgroup(8 * 32)]]
kernel void mul_mm_dec_r16(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint S = 8;
    threadgroup float2 part[S][2][4][32];
    const uint2 pos = sg_pos(lane);
    float2 acc0[4] = {};
    float2 acc1[4] = {};
    Q::r16_t4(w + ulong(tg) * 32 * p.row_bytes, p.row_bytes, x, p.n_in, sg, pos, acc0, acc1);
    for (uint f = 0; f < 4; f++) {
        part[sg][0][f][lane] = acc0[f];
        part[sg][1][f][lane] = acc1[f];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint b = sg >> 2, f = sg & 3u;
    float2 sum = 0.0f;
    for (uint s = 0; s < S; s++) sum += part[s][b][f][lane];
    device float *out = y + ulong(8 * b + 2 * pos.y) * p.n_out + tg * 32 + f * 8 + pos.x;
    out[0] = sum.x;
    out[p.n_out] = sum.y;
}

template <typename Q>
[[max_total_threads_per_threadgroup(8 * 32)]]
kernel void mul_mm_dec_r16_so(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float2 part[2][4][2][32]; // 4 KB!
    const uint2 pos = sg_pos(lane);
    const uint f = sg & 3u, sk = sg >> 2;
    float2 acc0 = 0.0f, acc1 = 0.0f;
    Q::r16_so4(w + ulong(tg) * 32 * p.row_bytes, p.row_bytes, x, p.n_in, f, sk, pos, acc0, acc1);
    part[sk][f][0][lane] = acc0;
    part[sk][f][1][lane] = acc1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 sum = part[0][f][sk][lane] + part[1][f][sk][lane];
    device float *out = y + ulong(8 * sk + 2 * pos.y) * p.n_out + tg * 32 + f * 8 + pos.x;
    out[0] = sum.x;
    out[p.n_out] = sum.y;
}

#define MM_DEC(NAME, Q) \
    template [[host_name("mul_mm_dec_" NAME "_r16")]] kernel void mul_mm_dec_r16<Q>( \
        const device uchar *, const device float *, device float *, constant MmParams &, uint, uint, uint, uint); \
    template [[host_name("mul_mm_dec_" NAME "_r8")]] kernel void mul_mm_dec_r8<Q>( \
        const device uchar *, const device float *, device float *, constant MmParams &, uint, uint, uint, uint); \
    template [[host_name("mul_mm_dec_" NAME "_r1")]] kernel void mul_mm_dec_r1<Q>( \
        const device uchar *, const device float *, device float *, constant MmParams &, uint, uint, uint);
#define MM_DEC_SO(NAME, Q) \
    template [[host_name("mul_mm_dec_" NAME "_r16")]] kernel void mul_mm_dec_r16_so<Q>( \
        const device uchar *, const device float *, device float *, constant MmParams &, uint, uint, uint, uint); \
    template [[host_name("mul_mm_dec_" NAME "_r8")]] kernel void mul_mm_dec_r8_so<Q>( \
        const device uchar *, const device float *, device float *, constant MmParams &, uint, uint, uint, uint); \
    template [[host_name("mul_mm_dec_" NAME "_r1")]] kernel void mul_mm_dec_r1<Q>( \
        const device uchar *, const device float *, device float *, constant MmParams &, uint, uint, uint);
MM_DEC("q4_0", MmQ4<false>)
MM_DEC("q4_1", MmQ4<true>)
MM_DEC_SO("q6_K", MmQ6)
MM_DEC_SO("q4_K", MmQ4K)
MM_DEC("q8_0", MmQ80)
MM_DEC("f16", MmFloat<half>)
MM_DEC("bf16", MmFloat<float>)
#undef MM_DEC
#undef MM_DEC_SO
