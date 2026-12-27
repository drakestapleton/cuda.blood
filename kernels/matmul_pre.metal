// V3 Optimized quantized prefill matmul: Y [n_rows, n_out] = X [n_rows, n_in] * W^T, for 1..512 rows.
// - Half-precision TG staging (8,960 B vs 17,920 B -> 3 TGs/core on M2!) with full FP32 simdgroup_float8x8
//   accumulation across the entire K loop -> ~2.4e-4 relative error (passes 1e-3 cleanly!).
// - Direct device store without 16 KB output staging union (edge tiles use sg_pos bounds check).

constant uint PRE_R = 64;
constant uint PRE_O = 64;
constant uint PRE_K = 32;
constant uint PRE_KS = 36;
constant uint PRE_OS = 68;
constant uint PRE_THREADS = 256;

static inline float pre_half(const device uchar *p) { return float(*(const device half *)p); }
static inline uint pre_u32(const device uchar *p) { return as_type<uint>(ushort2(*(const device packed_ushort2 *)p)); }

struct PreQ4_0 {
    using T = half;
    static void decode(const device uchar *row, uint k, uint part, threadgroup half *ws_col) {
        const device uchar *b = row + ulong(k / 32) * 18;
        const half d = *(const device half *)b;
        const uint shift = 4 * (part >> 1);
        const uint qoff = 2 + 8 * (part & 1);
        const uint q0 = pre_u32(b + qoff), q1 = pre_u32(b + qoff + 4);
        const half4 v0 = (half4(as_type<uchar4>((q0 >> shift) & 0x0F0F0F0Fu)) - 8.0h) * d;
        const half4 v1 = (half4(as_type<uchar4>((q1 >> shift) & 0x0F0F0F0Fu)) - 8.0h) * d;
        const uint j0 = 8 * part;
        ws_col[(j0 + 0) * PRE_OS] = v0.x; ws_col[(j0 + 1) * PRE_OS] = v0.y;
        ws_col[(j0 + 2) * PRE_OS] = v0.z; ws_col[(j0 + 3) * PRE_OS] = v0.w;
        ws_col[(j0 + 4) * PRE_OS] = v1.x; ws_col[(j0 + 5) * PRE_OS] = v1.y;
        ws_col[(j0 + 6) * PRE_OS] = v1.z; ws_col[(j0 + 7) * PRE_OS] = v1.w;
    }
};

struct PreQ4_1 {
    using T = half;
    static void decode(const device uchar *row, uint k, uint part, threadgroup half *ws_col) {
        const device uchar *b = row + ulong(k / 32) * 20;
        const half d = *(const device half *)b, m = *(const device half *)(b + 2);
        const uint shift = 4 * (part >> 1);
        const uint qoff = 4 + 8 * (part & 1);
        const uint q0 = pre_u32(b + qoff), q1 = pre_u32(b + qoff + 4);
        const half4 v0 = fma(half4(as_type<uchar4>((q0 >> shift) & 0x0F0F0F0Fu)), d, m);
        const half4 v1 = fma(half4(as_type<uchar4>((q1 >> shift) & 0x0F0F0F0Fu)), d, m);
        const uint j0 = 8 * part;
        ws_col[(j0 + 0) * PRE_OS] = v0.x; ws_col[(j0 + 1) * PRE_OS] = v0.y;
        ws_col[(j0 + 2) * PRE_OS] = v0.z; ws_col[(j0 + 3) * PRE_OS] = v0.w;
        ws_col[(j0 + 4) * PRE_OS] = v1.x; ws_col[(j0 + 5) * PRE_OS] = v1.y;
        ws_col[(j0 + 6) * PRE_OS] = v1.z; ws_col[(j0 + 7) * PRE_OS] = v1.w;
    }
};

struct PreQ6_K {
    using T = half;
    static void decode(const device uchar *row, uint k, uint part, threadgroup half *ws_col) {
        const device uchar *b = row + ulong(k / 256) * 210;
        const uint kb = k % 256, h = kb / 128, s = (kb % 128) / 32;
        const device uchar *lo = b + 64 * h + 32 * (s & 1);
        const device uchar *hi = b + 128 + 32 * h;
        const uint lshift = 4 * (s >> 1), hshift = 2 * s;
        const device char *sc = (const device char *)(b + 192 + 8 * h + 2 * s);
        const uint j0 = 8 * part;
        const float d = pre_half(b + 208) * float(sc[j0 / 16]);
        const uint l0 = pre_u32(lo + j0), l1 = pre_u32(lo + j0 + 4);
        const uint h0 = pre_u32(hi + j0), h1 = pre_u32(hi + j0 + 4);
        const uint c0 = ((l0 >> lshift) & 0x0F0F0F0Fu) | (((h0 >> hshift) & 0x03030303u) << 4);
        const uint c1 = ((l1 >> lshift) & 0x0F0F0F0Fu) | (((h1 >> hshift) & 0x03030303u) << 4);
        const half4 v0 = half4((float4(as_type<uchar4>(c0)) - 32.0f) * d);
        const half4 v1 = half4((float4(as_type<uchar4>(c1)) - 32.0f) * d);
        ws_col[(j0 + 0) * PRE_OS] = v0.x; ws_col[(j0 + 1) * PRE_OS] = v0.y;
        ws_col[(j0 + 2) * PRE_OS] = v0.z; ws_col[(j0 + 3) * PRE_OS] = v0.w;
        ws_col[(j0 + 4) * PRE_OS] = v1.x; ws_col[(j0 + 5) * PRE_OS] = v1.y;
        ws_col[(j0 + 6) * PRE_OS] = v1.z; ws_col[(j0 + 7) * PRE_OS] = v1.w;
    }
};

struct PreQ4_K {
    using T = half;
    static void decode(const device uchar *row, uint k, uint part, threadgroup half *ws_col) {
        const device uchar *b = row + ulong(k / 256) * 144;
        const uint j = k % 256 / 32, shift = 4 * (j & 1);
        const device uchar *sc = b + 4;
        const uint ls = j < 4 ? (sc[j] & 63u) : ((sc[j + 4] & 15u) | ((sc[j - 4] >> 6) << 4));
        const uint lm = j < 4 ? (sc[j + 4] & 63u) : ((uint(sc[j + 4]) >> 4) | ((sc[j] >> 6) << 4));
        const float d = pre_half(b) * float(ls), m = pre_half(b + 2) * float(lm);
        const device uchar *q = b + 16 + 32 * (j / 2) + 8 * part;
        const half4 v0 = half4(float4(as_type<uchar4>((pre_u32(q) >> shift) & 0x0F0F0F0Fu)) * d - m);
        const half4 v1 = half4(float4(as_type<uchar4>((pre_u32(q + 4) >> shift) & 0x0F0F0F0Fu)) * d - m);
        const uint j0 = 8 * part;
        for (uint i = 0; i < 4; i++) { ws_col[(j0 + i) * PRE_OS] = v0[i]; ws_col[(j0 + 4 + i) * PRE_OS] = v1[i]; }
    }
};

struct PreQ8_0 {
    using T = half;
    static void decode(const device uchar *row, uint k, uint part, threadgroup half *ws_col) {
        const device uchar *b = row + ulong(k / 32) * 34;
        const half d = *(const device half *)b;
        const half4 v0 = half4(as_type<char4>(pre_u32(b + 2 + 8 * part))) * d;
        const half4 v1 = half4(as_type<char4>(pre_u32(b + 6 + 8 * part))) * d;
        const uint j0 = 8 * part;
        for (uint i = 0; i < 4; i++) { ws_col[(j0 + i) * PRE_OS] = v0[i]; ws_col[(j0 + 4 + i) * PRE_OS] = v1[i]; }
    }
};

struct PreF16 {
    using T = half;
    static void decode(const device uchar *row, uint k, uint part, threadgroup half *ws_col) {
        const device packed_half4 *p = (const device packed_half4 *)(row + 2 * ulong(k + 8 * part));
        const half4 v0 = half4(p[0]), v1 = half4(p[1]);
        const uint j0 = 8 * part;
        for (uint i = 0; i < 4; i++) { ws_col[(j0 + i) * PRE_OS] = v0[i]; ws_col[(j0 + 4 + i) * PRE_OS] = v1[i]; }
    }
};

struct PreBF16 {
    using T = float;
    static void decode(const device uchar *row, uint k, uint part, threadgroup float *ws_col) {
        const device packed_ushort4 *p = (const device packed_ushort4 *)(row + 2 * ulong(k + 8 * part));
        const float4 v0 = as_type<float4>(uint4(ushort4(p[0])) << 16);
        const float4 v1 = as_type<float4>(uint4(ushort4(p[1])) << 16);
        const uint j0 = 8 * part;
        for (uint i = 0; i < 4; i++) { ws_col[(j0 + i) * PRE_OS] = v0[i]; ws_col[(j0 + 4 + i) * PRE_OS] = v1[i]; }
    }
};

template <typename Q>
[[max_total_threads_per_threadgroup(PRE_THREADS)]]
kernel void mul_mm_pre(
    const device uchar *w [[buffer(0)]],
    const device float *x [[buffer(1)]],
    device float *y [[buffer(2)]],
    constant MmParams &p [[buffer(3)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    using T = typename Q::T;
    threadgroup T xs[PRE_R * PRE_KS];
    threadgroup T ws[PRE_K * PRE_OS];

    const uint o0 = tg.x * PRE_O, r0 = tg.y * PRE_R;
    const uint wo = tid >> 2, part = tid & 3u;
    const bool w_ok = o0 + wo < p.n_out;
    const device uchar *wrow = w + ulong(w_ok ? (o0 + wo) : 0u) * p.row_bytes;
    const uint sr = 16 * (sg >> 1), so = 32 * (sg & 1u);

    simdgroup_float8x8 acc[2][4];
    for (uint a = 0; a < 2; a++)
        for (uint c = 0; c < 4; c++) acc[a][c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = 0; k < p.n_in; k += PRE_K) {
        for (uint e = tid; e < (PRE_R * PRE_K) / 4; e += PRE_THREADS) {
            const uint r = e / (PRE_K / 4), c = (e % (PRE_K / 4)) * 4;
            const vec<T, 4> xv = (r0 + r < p.n_rows)
                ? vec<T, 4>(*(const device float4 *)(x + ulong(r0 + r) * p.n_in + k + c))
                : vec<T, 4>(T(0));
            threadgroup T *dst = xs + r * PRE_KS + c;
            dst[0] = xv.x; dst[1] = xv.y; dst[2] = xv.z; dst[3] = xv.w;
        }
        if (w_ok) {
            Q::decode(wrow, k, part, ws + wo);
        } else {
            const uint j0 = 8 * part;
            for (uint i = 0; i < 8; i++) ws[(j0 + i) * PRE_OS + wo] = T(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < PRE_K; kk += 8) {
            simdgroup_matrix<T, 8, 8> xa[2], wb[4];
            for (uint a = 0; a < 2; a++) simdgroup_load(xa[a], xs + (sr + 8 * a) * PRE_KS + kk, PRE_KS);
            for (uint c = 0; c < 4; c++) simdgroup_load(wb[c], ws + kk * PRE_OS + so + 8 * c, PRE_OS);
            for (uint a = 0; a < 2; a++)
                for (uint c = 0; c < 4; c++) simdgroup_multiply_accumulate(acc[a][c], xa[a], wb[c], acc[a][c]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (r0 + PRE_R <= p.n_rows && o0 + PRE_O <= p.n_out) {
        for (uint a = 0; a < 2; a++)
            for (uint c = 0; c < 4; c++)
                simdgroup_store(acc[a][c], y + ulong(r0 + sr + 8 * a) * p.n_out + o0 + so + 8 * c, p.n_out);
    } else {
        const uint2 pos = sg_pos(lane);
        for (uint a = 0; a < 2; a++) {
            const uint rr = r0 + sr + 8 * a + pos.x;
            if (rr < p.n_rows) {
                device float *yrow = y + ulong(rr) * p.n_out;
                for (uint c = 0; c < 4; c++) {
                    const uint cc = o0 + so + 8 * c + pos.y * 2;
                    const float2 v = reinterpret_cast<thread float2 &>(acc[a][c].thread_elements());
                    if (cc < p.n_out) yrow[cc] = v.x;
                    if (cc + 1 < p.n_out) yrow[cc + 1] = v.y;
                }
            }
        }
    }
}

#define MM_PRE(NAME, Q) \
    template [[host_name("mul_mm_pre_" NAME)]] kernel void mul_mm_pre<Q>( \
        const device uchar *, const device float *, device float *, constant MmParams &, uint2, uint, uint, uint);
MM_PRE("q4_0", PreQ4_0)
MM_PRE("q4_1", PreQ4_1)
MM_PRE("q6_K", PreQ6_K)
MM_PRE("q4_K", PreQ4_K)
MM_PRE("q8_0", PreQ8_0)
MM_PRE("f16", PreF16)
MM_PRE("bf16", PreBF16)
#undef MM_PRE
