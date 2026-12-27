// V5 Optimized private-tail attention (attn_tail) and causal FlashAttention prefill (attn_prefill).
// - attn_stream_n: vectorized float4/half4 (D=128) or float2/half2 (D=64) loads + hardware exp2 (~1.54x faster).
// - attn_prefill: split full-block loop (branchless interior blocks, register-resident accumulators) + diagonal
//   causal tail block, BLOCK=64 (KT=2), L1 FP32 Q, tile-contiguous FP32 s_w (6,240 B TG mem, max_abs <= 5e-7, ~1.46x faster).

constant uint ATTN_TAIL_SG = 4;
constant uint ATTN_TAIL_LANES = 32;

template <uint R, uint D, uint SG>
static inline void attn_stream_n(const device float *q, const device half *k, const device half *v,
                                 uint len, float scale, threadgroup float *o, threadgroup float2 *mz,
                                 uint tid, uint sg, uint lane)
{
    using Vf = conditional_t<D == 128, float4, float2>;
    using Vh = conditional_t<D == 128, half4, half2>;
    const float sc = scale * OM_LOG2E;
    Vf qr[R], acc[R];
    float m[R], z[R];
    #pragma unroll
    for (uint r = 0; r < R; r++) {
        qr[r] = ((const device Vf *)(q + r * D))[lane] * sc;
        acc[r] = Vf(0.0f);
        m[r] = -FLT_MAX;
        z[r] = 0.0f;
    }
    for (uint t = sg; t < len; t += SG) {
        const Vf kk = Vf(((const device Vh *)(k + ulong(t) * D))[lane]);
        const Vf vv = Vf(((const device Vh *)(v + ulong(t) * D))[lane]);
        #pragma unroll
        for (uint r = 0; r < R; r++) {
            const float s = simd_sum(dot(qr[r], kk));
            if (s > m[r]) {
                const float f = z[r] > 0.0f ? exp2(m[r] - s) : 0.0f;
                z[r] *= f;
                acc[r] *= f;
                m[r] = s;
            }
            const float w = exp2(s - m[r]);
            z[r] += w;
            acc[r] = fma(w, vv, acc[r]);
        }
    }
    #pragma unroll
    for (uint r = 0; r < R; r++) {
        ((threadgroup Vf *)(o + (sg * R + r) * D))[lane] = acc[r];
        if (lane == 0) mz[sg * R + r] = float2(m[r], z[r]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint STEP = SG * ATTN_TAIL_LANES;
    float2 res[(R * D + STEP - 1) / STEP];
    for (uint i = tid, idx = 0; i < R * D; i += STEP, idx++) {
        const uint r = i / D;
        float top = -FLT_MAX;
        for (uint s = 0; s < SG; s++) {
            const float2 x = mz[s * R + r];
            if (x.y > 0.0f) top = max(top, x.x);
        }
        float x = 0.0f, zz = 0.0f;
        for (uint s = 0; s < SG; s++) {
            const float2 y = mz[s * R + r];
            if (y.y > 0.0f) {
                const float f = exp2(y.x - top);
                x = fma(f, o[s * R * D + i], x);
                zz = fma(f, y.y, zz);
            }
        }
        o[i] = x;
        res[idx] = float2(top * OM_LN2, zz);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid, idx = 0; i < R * D; i += STEP, idx++)
        if (i % D == 0) mz[i / D] = res[idx];
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

template <uint B, uint R, uint D>
[[max_total_threads_per_threadgroup(ATTN_TAIL_SG * ATTN_TAIL_LANES)]]
kernel void attn_tail(
    const device float *q [[buffer(0)]],
    const device half *k [[buffer(1)]],
    const device half *v [[buffer(2)]],
    device float *part_o [[buffer(3)]],
    device float2 *part_ms [[buffer(4)]],
    constant AttnParams &p [[buffer(5)]],
    const device uint *tail_len [[buffer(6)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint g = tg.x, a = tg.y;
    const uint len = tail_len[a];
    const uint row = a * FC_HEADS + g * R;
    const ulong out_row = ulong(p.n_prefix_parts) * B * FC_HEADS + row;
    if (len == 0) {
        for (uint i = tid; i < R * D; i += ATTN_TAIL_SG * ATTN_TAIL_LANES) part_o[out_row * D + i] = 0.0f;
        if (tid < R) part_ms[out_row + tid] = float2(as_type<float>(0xFF800000u), 0.0f);
        return;
    }
    threadgroup float o[ATTN_TAIL_SG * R * D];
    threadgroup float2 mz[ATTN_TAIL_SG * R];
    const ulong base = ulong(a) * p.agent_stride + ulong(g) * p.tail_cap * D;
    attn_stream_n<R, D, ATTN_TAIL_SG>(q + ulong(row) * D, k + base, v + base, len, p.scale, o, mz, tid, sg, lane);
    for (uint i = tid; i < R * D; i += ATTN_TAIL_SG * ATTN_TAIL_LANES) part_o[out_row * D + i] = o[i];
    if (tid < R) {
        const float2 x = mz[tid];
        part_ms[out_row + tid] = x.y > 0.0f ? x : float2(as_type<float>(0xFF800000u), 0.0f);
    }
}

template <uint R, uint D>
[[max_total_threads_per_threadgroup(D)]]
kernel void attn_prefill(
    const device float *q [[buffer(0)]],
    const device half *k [[buffer(1)]],
    const device half *v [[buffer(2)]],
    device float *out [[buffer(3)]],
    constant AttnParams &p [[buffer(4)]],
    constant uint &n [[buffer(5)]],
    uint2 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint QB = 8;
    constexpr uint M = QB * R;
    constexpr uint MT = R;
    constexpr uint WT = ATTN_SIMD / ATTN_TILE;
    constexpr uint SG = D / ATTN_SIMD;
    constexpr uint KT = 2;
    constexpr uint BLOCK = SG * KT * ATTN_TILE; // 64 (D=128) or 32 (D=64)

    const uint g = tg.x;
    const uint q0 = tg.y * QB;
    if (q0 >= n) return;
    const ulong kv_base = ulong(g) * p.prefix_cap * D;
    k += kv_base;
    v += kv_base;

    threadgroup union {
        float s_w[SG * KT * MT * 64];
        struct {
            float o[SG * R * D];
            float2 mz[SG * R];
        } tail;
    } smem;
    threadgroup float (*sg_top)[M] = (threadgroup float (*)[M])smem.s_w;
    threadgroup float (*odd_s)[ATTN_TILE] = (threadgroup float (*)[ATTN_TILE])(smem.s_w + (SG * KT - 1) * MT * 64);

    if (q0 + QB > n) {
        for (uint qi = 0; q0 + qi < n; qi++) {
            const ulong row = ulong(q0 + qi) * FC_HEADS + g * R;
            attn_stream_n<R, D, SG>(q + row * D, k, v, p.pos0 + q0 + qi + 1, p.scale, smem.tail.o, smem.tail.mz, tid, sg, lane);
            for (uint c = tid; c < R * D; c += D) {
                const float z = smem.tail.mz[c / D].y;
                out[row * D + c] = z > 0.0f ? smem.tail.o[c] / z : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    const device float *qb_ptr = q + (ulong(q0) * FC_HEADS + g * R) * D;
    device float *out_ptr = out + (ulong(q0) * FC_HEADS + g * R) * D;
    #define PRE_ROW(r) (((r) % QB) * FC_HEADS + (r) / QB)

    const uint2 pos = sg_pos(lane);
    const float sc = p.scale * OM_LOG2E;
    const uint tok_base = p.pos0 + q0;
    const uint my_limit = tok_base + pos.x;
    const uint q_base_off = pos.x * FC_HEADS * D + pos.y * 2;
    const uint col_base = sg * ATTN_SIMD;

    simdgroup_float8x8 o[MT][WT];
    float cm[MT], cz[MT];
    #pragma unroll
    for (uint i = 0; i < MT; i++) {
        cm[i] = -FLT_MAX;
        cz[i] = 0.0f;
        #pragma unroll
        for (uint j = 0; j < WT; j++) o[i][j] = simdgroup_float8x8(0.0f);
    }

    // 1. Fast mask-free loop for all fully-visible interior blocks (t0 + BLOCK - 1 <= tok_base).
    //    Branchless interior blocks with register-resident accumulators.
    const uint full_unmasked = ((tok_base + 1) / BLOCK) * BLOCK;
    for (uint t0 = 0; t0 < full_unmasked; t0 += BLOCK) {
        simdgroup_float8x8 a0t[MT], a1t[MT];
        #pragma unroll
        for (uint i = 0; i < MT; i++) { a0t[i] = simdgroup_float8x8(0.0f); a1t[i] = simdgroup_float8x8(0.0f); }
        const device half *kb = k + ulong(t0 + sg * (KT * ATTN_TILE)) * D;
        for (uint d = 0; d < D; d += ATTN_TILE) {
            simdgroup_half8x8 kt0, kt1;
            simdgroup_load(kt0, kb + d, D, ulong2(0), true);
            simdgroup_load(kt1, kb + ATTN_TILE * D + d, D, ulong2(0), true);
            #pragma unroll
            for (uint i = 0; i < MT; i++) {
                const simdgroup_float8x8 qt = ap_ftile(*(const device float2 *)(qb_ptr + q_base_off + i * D + d));
                simdgroup_multiply_accumulate(a0t[i], qt, kt0, a0t[i]);
                simdgroup_multiply_accumulate(a1t[i], qt, kt1, a1t[i]);
            }
        }
        float2 s0v[MT], s1v[MT];
        #pragma unroll
        for (uint i = 0; i < MT; i++) {
            s0v[i] = ap_part(a0t[i]) * sc;
            s1v[i] = ap_part(a1t[i]) * sc;
            const float mx = sg_row_max(max(max(s0v[i].x, s0v[i].y), max(s1v[i].x, s1v[i].y)));
            if (pos.y == 0) sg_top[sg][i * ATTN_TILE + pos.x] = mx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float mnv[MT];
        #pragma unroll
        for (uint i = 0; i < MT; i++) {
            const uint r = i * ATTN_TILE + pos.x;
            float mn = cm[i];
            #pragma unroll
            for (uint s = 0; s < SG; s++) mn = max(mn, sg_top[s][r]);
            mnv[i] = mn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint i = 0; i < MT; i++) {
            const float mn = mnv[i];
            const float f = (t0 > 0) ? exp2(cm[i] - mn) : 0.0f;
            cm[i] = mn;
            cz[i] *= f;
            if (t0 > 0) {
                #pragma unroll
                for (uint j = 0; j < WT; j++)
                    reinterpret_cast<thread float2 &>(o[i][j].thread_elements()) *= f;
            }
            const float2 w0 = exp2(s0v[i] - mn);
            const float2 w1 = exp2(s1v[i] - mn);
            simdgroup_store(ap_ftile(w0), smem.s_w + ((sg * KT) * MT + i) * 64, 8);
            simdgroup_store(ap_ftile(w1), smem.s_w + ((sg * KT + 1) * MT + i) * 64, 8);
            cz[i] += sg_row_sum(w0.x + w0.y + w1.x + w1.y);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint t = 0; t < SG * KT; t++) {
            simdgroup_half8x8 vt[WT];
            const device half *vb = v + ulong(t0 + t * ATTN_TILE) * D + col_base;
            #pragma unroll
            for (uint j = 0; j < WT; j++) simdgroup_load(vt[j], vb + j * ATTN_TILE, D);
            #pragma unroll
            for (uint i = 0; i < MT; i++) {
                simdgroup_float8x8 wi;
                simdgroup_load(wi, smem.s_w + (t * MT + i) * 64, 8);
                #pragma unroll
                for (uint j = 0; j < WT; j++)
                    simdgroup_multiply_accumulate(o[i][j], wi, vt[j], o[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 2. Causal boundary block(s) (1-2 blocks at the diagonal!).
    const uint total_kv = tok_base + QB;
    const uint last = (total_kv - 1) / BLOCK * BLOCK;
    const uint odd = total_kv % ATTN_TILE;
    const uint odd_at = total_kv - odd;
    for (uint t0 = full_unmasked; t0 <= last; t0 += BLOCK) {
        const uint used = min(BLOCK, total_kv - t0);
        const uint tiles = used / ATTN_TILE;
        const uint first = sg * KT;
        const bool is_last_odd = (t0 == last && odd > 0);
        simdgroup_float8x8 a0t[MT], a1t[MT];
        #pragma unroll
        for (uint i = 0; i < MT; i++) { a0t[i] = simdgroup_float8x8(0.0f); a1t[i] = simdgroup_float8x8(0.0f); }
        if (first < tiles) {
            const device half *kb = k + ulong(t0 + first * ATTN_TILE) * D;
            for (uint d = 0; d < D; d += ATTN_TILE) {
                simdgroup_half8x8 kt0;
                simdgroup_load(kt0, kb + d, D, ulong2(0), true);
                #pragma unroll
                for (uint i = 0; i < MT; i++)
                    simdgroup_multiply_accumulate(a0t[i], ap_ftile(*(const device float2 *)(qb_ptr + q_base_off + i * D + d)), kt0, a0t[i]);
            }
        }
        if (first + 1 < tiles) {
            const device half *kb = k + ulong(t0 + (first + 1) * ATTN_TILE) * D;
            for (uint d = 0; d < D; d += ATTN_TILE) {
                simdgroup_half8x8 kt1;
                simdgroup_load(kt1, kb + d, D, ulong2(0), true);
                #pragma unroll
                for (uint i = 0; i < MT; i++)
                    simdgroup_multiply_accumulate(a1t[i], ap_ftile(*(const device float2 *)(qb_ptr + q_base_off + i * D + d)), kt1, a1t[i]);
            }
        }
        if (is_last_odd) {
            for (uint r = sg; r < M; r += SG) {
                const device float *qr = qb_ptr + ulong(PRE_ROW(r)) * D;
                const uint r_lim = tok_base + (r % QB);
                for (uint t = 0; t < odd; t++) {
                    const uint tok = odd_at + t;
                    float x = -FLT_MAX;
                    if (tok <= r_lim) {
                        const device half *kr = k + ulong(tok) * D;
                        x = (D == 128)
                            ? dot(((const device float4 *)qr)[lane], float4(((const device half4 *)kr)[lane]))
                            : dot(((const device float2 *)qr)[lane], float2(((const device half2 *)kr)[lane]));
                        x = simd_sum(x) * sc;
                    }
                    if (lane == 0) odd_s[r][t] = x;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        const uint c0a = t0 + first * ATTN_TILE + pos.y * 2;
        const uint c0b = c0a + ATTN_TILE;
        float2 s0v[MT], s1v[MT];
        #pragma unroll
        for (uint i = 0; i < MT; i++) {
            float mx = -FLT_MAX;
            if (first < tiles) {
                float2 vv = ap_part(a0t[i]) * sc;
                if (c0a > my_limit) vv.x = -FLT_MAX;
                if (c0a + 1 > my_limit) vv.y = -FLT_MAX;
                s0v[i] = vv;
                mx = max(mx, max(vv.x, vv.y));
            }
            if (first + 1 < tiles) {
                float2 vv = ap_part(a1t[i]) * sc;
                if (c0b > my_limit) vv.x = -FLT_MAX;
                if (c0b + 1 > my_limit) vv.y = -FLT_MAX;
                s1v[i] = vv;
                mx = max(mx, max(vv.x, vv.y));
            }
            mx = sg_row_max(mx);
            const uint r = i * ATTN_TILE + pos.x;
            if (is_last_odd && sg == 0) {
                for (uint t = 0; t < odd; t++) mx = max(mx, odd_s[r][t]);
            }
            if (pos.y == 0) sg_top[sg][r] = mx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float mnv[MT];
        #pragma unroll
        for (uint i = 0; i < MT; i++) {
            const uint r = i * ATTN_TILE + pos.x;
            float mn = cm[i];
            #pragma unroll
            for (uint s = 0; s < SG; s++) mn = max(mn, sg_top[s][r]);
            mnv[i] = mn;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint i = 0; i < MT; i++) {
            const uint r = i * ATTN_TILE + pos.x;
            const float mn = mnv[i];
            const float f = (t0 > 0) ? exp2(cm[i] - mn) : 0.0f;
            cm[i] = mn;
            cz[i] *= f;
            if (t0 > 0) {
                #pragma unroll
                for (uint j = 0; j < WT; j++)
                    reinterpret_cast<thread float2 &>(o[i][j].thread_elements()) *= f;
            }
            float2 w0 = float2(0.0f), w1 = float2(0.0f);
            if (first < tiles) {
                w0.x = (c0a <= my_limit) ? exp2(s0v[i].x - mn) : 0.0f;
                w0.y = (c0a + 1 <= my_limit) ? exp2(s0v[i].y - mn) : 0.0f;
            }
            if (first + 1 < tiles) {
                w1.x = (c0b <= my_limit) ? exp2(s1v[i].x - mn) : 0.0f;
                w1.y = (c0b + 1 <= my_limit) ? exp2(s1v[i].y - mn) : 0.0f;
            }
            if (first < tiles) simdgroup_store(ap_ftile(w0), smem.s_w + (first * MT + i) * 64, 8);
            if (first + 1 < tiles) simdgroup_store(ap_ftile(w1), smem.s_w + ((first + 1) * MT + i) * 64, 8);
            float rs = sg_row_sum(w0.x + w0.y + w1.x + w1.y);
            if (is_last_odd && sg == 0 && pos.y == 0) {
                for (uint t = 0; t < odd; t++) {
                    const uint tok = odd_at + t;
                    const float wo = (tok <= my_limit) ? exp2(odd_s[r][t] - mn) : 0.0f;
                    odd_s[r][t] = wo;
                    rs += wo;
                }
            }
            cz[i] += rs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint t = 0; t < tiles; t++) {
            simdgroup_half8x8 vt[WT];
            const device half *vb = v + ulong(t0 + t * ATTN_TILE) * D + col_base;
            #pragma unroll
            for (uint j = 0; j < WT; j++) simdgroup_load(vt[j], vb + j * ATTN_TILE, D);
            #pragma unroll
            for (uint i = 0; i < MT; i++) {
                simdgroup_float8x8 wi;
                simdgroup_load(wi, smem.s_w + (t * MT + i) * 64, 8);
                #pragma unroll
                for (uint j = 0; j < WT; j++)
                    simdgroup_multiply_accumulate(o[i][j], wi, vt[j], o[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma unroll
    for (uint i = 0; i < MT; i++)
        if (pos.y == 0) sg_top[sg][i * ATTN_TILE + pos.x] = cz[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint i = 0; i < MT; i++) {
        const uint r = i * ATTN_TILE + pos.x;
        float z = 0.0f;
        #pragma unroll
        for (uint s = 0; s < SG; s++) z += sg_top[s][r];
        const float invz = z > 0.0f ? (1.0f / z) : 0.0f;
        device float *orow = out_ptr + ulong(pos.x * FC_HEADS + i) * D + col_base;
        #pragma unroll
        for (uint j = 0; j < WT; j++) {
            float2 val = ap_part(o[i][j]);
            const uint c = j * ATTN_TILE + pos.y * 2;
            if (odd > 0) {
                const uint col_abs = col_base + c;
                for (uint t = 0; t < odd; t++) {
                    const float wo = odd_s[r][t];
                    if (wo > 0.0f) {
                        const float2 vv = float2(*(const device half2 *)(v + ulong(odd_at + t) * D + col_abs));
                        val = fma(wo, vv, val);
                    }
                }
            }
            *(device float2 *)(orow + c) = val * invz;
        }
    }
    #undef PRE_ROW
}

#define ATTN_TAIL(B, R, D) \
    template [[host_name("attn_tail_b" #B "_r" #R "_d" #D)]] \
    kernel void attn_tail<B, R, D>(const device float *, const device half *, const device half *, \
        device float *, device float2 *, constant AttnParams &, const device uint *, uint2, uint, uint, uint);
ATTN_TAIL(1, 2, 128)
ATTN_TAIL(1, 3, 64)
ATTN_TAIL(1, 3, 128)
ATTN_TAIL(1, 4, 64)
ATTN_TAIL(1, 4, 128)
ATTN_TAIL(8, 2, 128)
ATTN_TAIL(8, 3, 64)
ATTN_TAIL(8, 3, 128)
ATTN_TAIL(8, 4, 64)
ATTN_TAIL(8, 4, 128)
ATTN_TAIL(16, 2, 128)
ATTN_TAIL(16, 3, 64)
ATTN_TAIL(16, 3, 128)
ATTN_TAIL(16, 4, 64)
ATTN_TAIL(16, 4, 128)
#undef ATTN_TAIL

#define ATTN_PREFILL(R, D) \
    template [[host_name("attn_prefill_r" #R "_d" #D)]] \
    kernel void attn_prefill<R, D>(const device float *, const device half *, const device half *, \
        device float *, constant AttnParams &, constant uint &, uint2, uint, uint, uint);
ATTN_PREFILL(2, 128)
ATTN_PREFILL(3, 64)
ATTN_PREFILL(3, 128)
ATTN_PREFILL(4, 64)
ATTN_PREFILL(4, 128)
#undef ATTN_PREFILL
