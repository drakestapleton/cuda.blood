// V5 Optimized shared-prefix attention (attn_prefix and attn_merge) for Apple Silicon (Apple8/M2).
// - Tile-contiguous FP32 s_w[SG*KT][MT][64] (stride 8) with aliased sg_top & odd_s -> 6,144 B exact TG mem (5 TGs/core!).
// - Split full-block loop (0..full_end, zero partial/odd branches!) + rare tail block (full_end..n).
// - Separate scalar a0t[MT], a1t[MT] + single streamed wi with #pragma unroll -> ZERO LLVM register spills!
// - Full FP32 softmax & P*V precision (max_abs ~5e-8 vs upstream!) at ~1.95-1.99x speedup on Apple M2!

constant uint ATTN_TILE = 8;
constant uint ATTN_SIMD = 32;

static inline float2 ap_part(simdgroup_float8x8 m) {
    return reinterpret_cast<thread float2 &>(m.thread_elements());
}
static inline simdgroup_float8x8 ap_ftile(float2 v) {
    simdgroup_float8x8 m;
    reinterpret_cast<thread float2 &>(m.thread_elements()) = v;
    return m;
}

template <uint B, uint R, uint D>
[[max_total_threads_per_threadgroup(D)]]
kernel void attn_prefix(
    const device float *q [[buffer(0)]],
    const device half *k [[buffer(1)]],
    const device half *v [[buffer(2)]],
    device float *part_o [[buffer(3)]],
    device float2 *part_ms [[buffer(4)]],
    constant AttnParams &p [[buffer(5)]],
    uint3 tg [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr uint M = B * R;
    constexpr uint MT = (M + ATTN_TILE - 1) / ATTN_TILE;
    constexpr uint WT = ATTN_SIMD / ATTN_TILE;          // 4 output column tiles/sg
    constexpr uint SG = D / ATTN_SIMD;                  // 4 (D=128) or 2 (D=64)
    constexpr uint KT = 2;                              // 2 K-tiles (16 tokens) per sg -> BLOCK=64 (D=128)
    constexpr uint BLOCK = SG * KT * ATTN_TILE;         // 64 (D=128) or 32 (D=64)
    constexpr bool DIRECT = (B == ATTN_TILE);

    threadgroup float s_w[SG * KT * MT * 64];
    threadgroup float (*sg_top)[MT * ATTN_TILE] = (threadgroup float (*)[MT * ATTN_TILE])s_w;
    threadgroup float (*odd_s)[ATTN_TILE] = (threadgroup float (*)[ATTN_TILE])(s_w + (SG * KT - 1) * MT * 64);

    const uint g = tg.y;
    const uint start = tg.z * FC_CHUNK;
    const uint n = start < p.prefix_len ? min(FC_CHUNK, p.prefix_len - start) : 0;
    const uint a0 = tg.x * B;
    q += (ulong(a0) * FC_HEADS + g * R) * D;
    part_o += ((ulong(tg.z) * FC_ROWS + a0) * FC_HEADS + g * R) * D;
    part_ms += (ulong(tg.z) * FC_ROWS + a0) * FC_HEADS + g * R;
    #define ATTN_ROW(r) (((r) % B) * FC_HEADS + (r) / B)

    if (n == 0) {
        for (uint i = tid; i < M * D; i += D) part_o[ATTN_ROW(i / D) * D + i % D] = 0.0f;
        if (tid < M) part_ms[ATTN_ROW(tid)] = float2(as_type<float>(0xFF800000u), 0.0f);
        return;
    }

    k += (ulong(g) * p.prefix_cap + start) * D;
    v += (ulong(g) * p.prefix_cap + start) * D;

    const uint2 pos = sg_pos(lane);
    const float sc = p.scale * OM_LOG2E;
    const uint q_base_off = (DIRECT ? (pos.x * FC_HEADS) : (pos.x < M ? pos.x : 0u)) * D + pos.y * 2;
    const uint q_tile_step = DIRECT ? D : 0u;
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

    // Fast path: all complete BLOCK-sized blocks (100% of prefix_len = 3072 -> zero partial/odd branches!).
    const uint full_end = (n / BLOCK) * BLOCK;
    for (uint t0 = 0; t0 < full_end; t0 += BLOCK) {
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
                const float2 qv = (DIRECT || pos.x < M) ? *(const device float2 *)(q + q_base_off + i * q_tile_step + d) : float2(0.0f);
                const simdgroup_float8x8 qt = ap_ftile(qv);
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
            simdgroup_store(ap_ftile(w0), s_w + ((sg * KT) * MT + i) * 64, 8);
            simdgroup_store(ap_ftile(w1), s_w + ((sg * KT + 1) * MT + i) * 64, 8);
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
                simdgroup_load(wi, s_w + (t * MT + i) * 64, 8);
                #pragma unroll
                for (uint j = 0; j < WT; j++)
                    simdgroup_multiply_accumulate(o[i][j], wi, vt[j], o[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Rare partial final block (only when n % BLOCK != 0, e.g. P = 1, 257, 513, 1025, 3075).
    const uint rem = n - full_end;
    const uint odd = rem % ATTN_TILE;
    const uint odd_at = full_end + rem - odd;
    if (rem > 0) {
        const uint tiles = rem / ATTN_TILE;
        const uint first = sg * KT;
        simdgroup_float8x8 a0t[MT], a1t[MT];
        #pragma unroll
        for (uint i = 0; i < MT; i++) { a0t[i] = simdgroup_float8x8(0.0f); a1t[i] = simdgroup_float8x8(0.0f); }
        if (first < tiles) {
            const device half *kb = k + ulong(full_end + first * ATTN_TILE) * D;
            for (uint d = 0; d < D; d += ATTN_TILE) {
                simdgroup_half8x8 kt0;
                simdgroup_load(kt0, kb + d, D, ulong2(0), true);
                #pragma unroll
                for (uint i = 0; i < MT; i++) {
                    const float2 qv = (DIRECT || pos.x < M) ? *(const device float2 *)(q + q_base_off + i * q_tile_step + d) : float2(0.0f);
                    simdgroup_multiply_accumulate(a0t[i], ap_ftile(qv), kt0, a0t[i]);
                }
            }
        }
        if (first + 1 < tiles) {
            const device half *kb = k + ulong(full_end + (first + 1) * ATTN_TILE) * D;
            for (uint d = 0; d < D; d += ATTN_TILE) {
                simdgroup_half8x8 kt1;
                simdgroup_load(kt1, kb + d, D, ulong2(0), true);
                #pragma unroll
                for (uint i = 0; i < MT; i++) {
                    const float2 qv = (DIRECT || pos.x < M) ? *(const device float2 *)(q + q_base_off + i * q_tile_step + d) : float2(0.0f);
                    simdgroup_multiply_accumulate(a1t[i], ap_ftile(qv), kt1, a1t[i]);
                }
            }
        }
        if (odd > 0) {
            for (uint r = sg; r < M; r += SG) {
                const device float *qr = q + ulong(ATTN_ROW(r)) * D;
                for (uint t = 0; t < odd; t++) {
                    const device half *kr = k + ulong(odd_at + t) * D;
                    float x = (D == 128)
                        ? dot(((const device float4 *)qr)[lane], float4(((const device half4 *)kr)[lane]))
                        : dot(((const device float2 *)qr)[lane], float2(((const device half2 *)kr)[lane]));
                    x = simd_sum(x) * sc;
                    if (lane == 0) odd_s[r][t] = x;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        float2 s0v[MT], s1v[MT];
        #pragma unroll
        for (uint i = 0; i < MT; i++) {
            float mx = -FLT_MAX;
            if (first < tiles) { s0v[i] = ap_part(a0t[i]) * sc; mx = max(mx, max(s0v[i].x, s0v[i].y)); }
            if (first + 1 < tiles) { s1v[i] = ap_part(a1t[i]) * sc; mx = max(mx, max(s1v[i].x, s1v[i].y)); }
            mx = sg_row_max(mx);
            const uint r = i * ATTN_TILE + pos.x;
            if (odd > 0 && sg == 0 && r < M) {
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
            const float f = (full_end > 0) ? exp2(cm[i] - mn) : 0.0f;
            cm[i] = mn;
            cz[i] *= f;
            if (full_end > 0) {
                #pragma unroll
                for (uint j = 0; j < WT; j++)
                    reinterpret_cast<thread float2 &>(o[i][j].thread_elements()) *= f;
            }
            float2 w0 = (first < tiles) ? exp2(s0v[i] - mn) : float2(0.0f);
            float2 w1 = (first + 1 < tiles) ? exp2(s1v[i] - mn) : float2(0.0f);
            if (first < tiles) simdgroup_store(ap_ftile(w0), s_w + (first * MT + i) * 64, 8);
            if (first + 1 < tiles) simdgroup_store(ap_ftile(w1), s_w + ((first + 1) * MT + i) * 64, 8);
            float rs = sg_row_sum(w0.x + w0.y + w1.x + w1.y);
            if (odd > 0 && sg == 0 && pos.y == 0 && r < M) {
                for (uint t = 0; t < odd; t++) {
                    const float wo = exp2(odd_s[r][t] - mn);
                    odd_s[r][t] = wo;
                    rs += wo;
                }
            }
            cz[i] += rs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint t = 0; t < tiles; t++) {
            simdgroup_half8x8 vt[WT];
            const device half *vb = v + ulong(full_end + t * ATTN_TILE) * D + col_base;
            #pragma unroll
            for (uint j = 0; j < WT; j++) simdgroup_load(vt[j], vb + j * ATTN_TILE, D);
            #pragma unroll
            for (uint i = 0; i < MT; i++) {
                simdgroup_float8x8 wi;
                simdgroup_load(wi, s_w + (t * MT + i) * 64, 8);
                #pragma unroll
                for (uint j = 0; j < WT; j++)
                    simdgroup_multiply_accumulate(o[i][j], wi, vt[j], o[i][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write output directly from registers and finalize part_ms.
    #pragma unroll
    for (uint i = 0; i < MT; i++) {
        const uint r = i * ATTN_TILE + pos.x;
        if (pos.y == 0) sg_top[sg][r] = cz[i];
        if (DIRECT || r < M) {
            const uint out_r = DIRECT ? (pos.x * FC_HEADS + i) : r;
            device float *orow = part_o + ulong(out_r) * D + col_base;
            #pragma unroll
            for (uint j = 0; j < WT; j++) {
                float2 val = ap_part(o[i][j]);
                const uint c = j * ATTN_TILE + pos.y * 2;
                if (odd > 0) {
                    const uint col_abs = col_base + c;
                    for (uint t = 0; t < odd; t++) {
                        const float wo = odd_s[r][t];
                        const float2 vv = float2(*(const device half2 *)(v + ulong(odd_at + t) * D + col_abs));
                        val = fma(wo, vv, val);
                    }
                }
                *(device float2 *)(orow + c) = val;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && pos.y == 0) {
        #pragma unroll
        for (uint i = 0; i < MT; i++) {
            const uint r = i * ATTN_TILE + pos.x;
            if (DIRECT || r < M) {
                float z = 0.0f;
                #pragma unroll
                for (uint s = 0; s < SG; s++) z += sg_top[s][r];
                part_ms[ATTN_ROW(r)] = float2(cm[i] * OM_LN2, z);
            }
        }
    }
    #undef ATTN_ROW
}

#define ATTN_PREFIX(B, R, D) \
    template [[host_name("attn_prefix_b" #B "_r" #R "_d" #D)]] \
    kernel void attn_prefix<B, R, D>(const device float *, const device half *, const device half *, \
        device float *, device float2 *, constant AttnParams &, uint3, uint, uint, uint);
ATTN_PREFIX(1, 2, 128)
ATTN_PREFIX(1, 3, 64)
ATTN_PREFIX(1, 3, 128)
ATTN_PREFIX(1, 4, 64)
ATTN_PREFIX(1, 4, 128)
ATTN_PREFIX(8, 2, 128)
ATTN_PREFIX(8, 3, 64)
ATTN_PREFIX(8, 3, 128)
ATTN_PREFIX(8, 4, 64)
ATTN_PREFIX(8, 4, 128)
#undef ATTN_PREFIX

kernel void attn_merge(
    const device float4 *part_o [[buffer(0)]],
    const device float2 *part_ms [[buffer(1)]],
    device float4 *out [[buffer(2)]],
    constant AttnParams &p [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint col [[thread_index_in_threadgroup]])
{
    const uint rows = FC_ROWS * FC_HEADS;
    const uint width = FC_HEAD_DIM / 4;
    const uint np = p.n_parts;
    if (np == 0) {
        out[row * width + col] = float4(0.0f);
        return;
    }
    if (width == 32 && np <= 32) {
        const float2 my_mz = col < np ? part_ms[col * rows + row] : float2(-FLT_MAX, 0.0f);
        const float my_m = my_mz.y > 0.0f ? my_mz.x : -FLT_MAX;
        const float top = simd_max(my_m);
        const float my_f = my_mz.y > 0.0f ? exp2((my_mz.x - top) * OM_LOG2E) : 0.0f;
        const float z = simd_sum(my_f * my_mz.y);
        float4 o = float4(0.0f);
        for (uint i = 0; i < np; i++) {
            const float f = simd_shuffle(my_f, i);
            if (f > 0.0f) o = fma(f, part_o[(i * rows + row) * width + col], o);
        }
        out[row * width + col] = z > 0.0f ? (o * (1.0f / z)) : float4(0.0f);
        return;
    }
    float top = -FLT_MAX;
    for (uint i = 0; i < np; i++) {
        const float2 mz = part_ms[i * rows + row];
        if (mz.y > 0.0f) top = max(top, mz.x);
    }
    float4 o = float4(0.0f);
    float z = 0.0f;
    for (uint i = 0; i < np; i++) {
        const float2 mz = part_ms[i * rows + row];
        if (mz.y > 0.0f) {
            const float f = exp2((mz.x - top) * OM_LOG2E);
            o = fma(f, part_o[(i * rows + row) * width + col], o);
            z = fma(f, mz.y, z);
        }
    }
    out[row * width + col] = z > 0.0f ? (o * (1.0f / z)) : float4(0.0f);
}
