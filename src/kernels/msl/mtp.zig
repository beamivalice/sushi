//! MTP top-32 ordinal selection MSL kernel sources (src/mtp.zig).
//! Pure MSL leaf — zero runtime Metal, MLX, or architecture imports.

pub const TOP32_ORDINAL_HEADER =
    \\inline uint sushi_top32_ordinal(float v) {
    \\    if (isnan(v))  { return 0xFFFFFFFFu; }
    \\    if (v == 0.0f) { return 0x80000000u; }
    \\    uint u = as_type<uint>(v);
    \\    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
    \\}
;
pub const TOP32_PARTIAL_SRC =
    \\const uint REAL_COUNT = (uint)RC;
    \\constexpr uint TG_SIZE    = 256;
    \\constexpr uint STRIDE     = 64u * 256u;
    \\const uint PER_THREAD = (REAL_COUNT + STRIDE - 1u) / STRIDE;
    \\constexpr uint TOPK       = 32;
    \\constexpr uint SIMD_SIZE  = 32;
    \\constexpr uint NSIMD      = TG_SIZE / SIMD_SIZE;
    \\constexpr uint PB         = (NSIMD * TOPK) / SIMD_SIZE;
    \\#ifndef SUSHI_METALLIB
    \\static_assert(PB <= 32, "PB exceeds tk2-bitmask width");
    \\#endif
    \\
    \\uint tile = threadgroup_position_in_grid.x;
    \\uint tid  = thread_position_in_threadgroup.x;
    \\uint lane = thread_index_in_simdgroup;
    \\uint sg   = simdgroup_index_in_threadgroup;
    \\
    \\uint ord[32];
    \\uint idx[32];
    \\for (uint t = 0; t < PER_THREAD; ++t) { ord[t] = 0u; idx[t] = 0u; }
    \\uint n = 0;
    \\for (uint i = tile * TG_SIZE + tid; i < REAL_COUNT; i += STRIDE) {
    \\    ord[n] = sushi_top32_ordinal(float(logits[i]));
    \\    idx[n] = i;
    \\    n++;
    \\}
    \\
    \\threadgroup uint sc_ord[NSIMD * TOPK];
    \\threadgroup uint sc_idx[NSIMD * TOPK];
    \\
    \\uint taken = 0u;
    \\for (uint r = 0; r < TOPK; ++r) {
    \\    uint bo = 0u, bi = 0u, bs = 0xFFFFFFFFu;
    \\    for (uint t = 0; t < PER_THREAD; ++t) {
    \\        if ((taken & (1u << t)) != 0u) { continue; }
    \\        if (ord[t] > bo || (ord[t] == bo && idx[t] > bi)) {
    \\            bo = ord[t]; bi = idx[t]; bs = t;
    \\        }
    \\    }
    \\    uint mo = simd_max(bo);
    \\    uint mi = simd_max((bo == mo) ? bi : 0u);
    \\    if (bs != 0xFFFFFFFFu && bo == mo && bi == mi) {
    \\        taken |= (1u << bs);
    \\    }
    \\    if (lane == 0) {
    \\        sc_ord[sg * TOPK + r] = mo;
    \\        sc_idx[sg * TOPK + r] = mi;
    \\    }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\if (sg == 0) {
    \\    uint o2[PB];
    \\    uint i2[PB];
    \\    for (uint t = 0; t < PB; ++t) {
    \\        uint p = t * SIMD_SIZE + lane;
    \\        o2[t] = sc_ord[p];
    \\        i2[t] = sc_idx[p];
    \\    }
    \\    uint tk2 = 0u;
    \\    for (uint r = 0; r < TOPK; ++r) {
    \\        uint bo = 0u, bi = 0u, bs = 0xFFFFFFFFu;
    \\        for (uint t = 0; t < PB; ++t) {
    \\            if ((tk2 & (1u << t)) != 0u) { continue; }
    \\            if (o2[t] > bo || (o2[t] == bo && i2[t] > bi)) {
    \\                bo = o2[t]; bi = i2[t]; bs = t;
    \\            }
    \\        }
    \\        uint mo = simd_max(bo);
    \\        uint mi = simd_max((bo == mo) ? bi : 0u);
    \\        if (bs != 0xFFFFFFFFu && bo == mo && bi == mi) {
    \\            tk2 |= (1u << bs);
    \\        }
    \\        if (lane == 0) {
    \\            cand_ord[tile * TOPK + r] = mo;
    \\            cand_idx[tile * TOPK + r] = mi;
    \\        }
    \\    }
    \\}
;
pub const TOP32_FINAL_SRC =
    \\constexpr uint TG_SIZE    = 256;
    \\constexpr uint PER_THREAD = 8;
    \\constexpr uint TOPK       = 32;
    \\constexpr uint SIMD_SIZE  = 32;
    \\constexpr uint NSIMD      = TG_SIZE / SIMD_SIZE;
    \\constexpr uint PB         = (NSIMD * TOPK) / SIMD_SIZE;
    \\
    \\uint tid  = thread_position_in_threadgroup.x;
    \\uint lane = thread_index_in_simdgroup;
    \\uint sg   = simdgroup_index_in_threadgroup;
    \\
    \\uint ord[PER_THREAD];
    \\uint idx[PER_THREAD];
    \\for (uint t = 0; t < PER_THREAD; ++t) {
    \\    uint p = t * TG_SIZE + tid;
    \\    ord[t] = cand_ord[p];
    \\    idx[t] = cand_idx[p];
    \\}
    \\
    \\threadgroup uint sc_ord[NSIMD * TOPK];
    \\threadgroup uint sc_idx[NSIMD * TOPK];
    \\
    \\uint taken = 0u;
    \\for (uint r = 0; r < TOPK; ++r) {
    \\    uint bo = 0u, bi = 0u, bs = 0xFFFFFFFFu;
    \\    for (uint t = 0; t < PER_THREAD; ++t) {
    \\        if ((taken & (1u << t)) != 0u) { continue; }
    \\        if (ord[t] > bo || (ord[t] == bo && idx[t] > bi)) {
    \\            bo = ord[t]; bi = idx[t]; bs = t;
    \\        }
    \\    }
    \\    uint mo = simd_max(bo);
    \\    uint mi = simd_max((bo == mo) ? bi : 0u);
    \\    if (bs != 0xFFFFFFFFu && bo == mo && bi == mi) {
    \\        taken |= (1u << bs);
    \\    }
    \\    if (lane == 0) {
    \\        sc_ord[sg * TOPK + r] = mo;
    \\        sc_idx[sg * TOPK + r] = mi;
    \\    }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\if (sg == 0) {
    \\    uint o2[PB];
    \\    uint i2[PB];
    \\    for (uint t = 0; t < PB; ++t) {
    \\        uint p = t * SIMD_SIZE + lane;
    \\        o2[t] = sc_ord[p];
    \\        i2[t] = sc_idx[p];
    \\    }
    \\    uint tk2 = 0u;
    \\    for (uint r = 0; r < TOPK; ++r) {
    \\        uint bo = 0u, bi = 0u, bs = 0xFFFFFFFFu;
    \\        for (uint t = 0; t < PB; ++t) {
    \\            if ((tk2 & (1u << t)) != 0u) { continue; }
    \\            if (o2[t] > bo || (o2[t] == bo && i2[t] > bi)) {
    \\                bo = o2[t]; bi = i2[t]; bs = t;
    \\            }
    \\        }
    \\        uint mo = simd_max(bo);
    \\        uint mi = simd_max((bo == mo) ? bi : 0u);
    \\        if (bs != 0xFFFFFFFFu && bo == mo && bi == mi) {
    \\            tk2 |= (1u << bs);
    \\        }
    \\        if (lane == 0) { token_ids[TOPK - 1u - r] = mi; }
    \\    }
    \\}
;

/// Single-CB indirect-dispatch early-stop gate (Chonk `shouldStop` parity):
/// `state` = `{ alive (0/1), count (executed steps), as_uint(cum_p), reserved }`.
/// `params` = `{ k, max_steps, vocab_size, n_words, as_uint(cum_p_thr), as_uint(step_p_thr) }`.
/// Updates `state`, records `tokens_out[k]` / `confs_out[k]` while alive, and copies
/// `full[0..n_words]` -> `cond[0..n_words]` iff step `k + 1` should execute.
pub const INDIRECT_GATE_STEP_SRC =
    \\const uint tid = thread_position_in_threadgroup.x;
    \\const uint k = params[0];
    \\const uint max_steps = params[1];
    \\const uint vocab_size = params[2];
    \\const uint n_words = params[3];
    \\const float cum_p_thr = as_type<float>(params[4]);
    \\const float step_p_thr = as_type<float>(params[5]);
    \\threadgroup uint go_tg;
    \\if (tid == 0) {
    \\    uint was_alive = state[0];
    \\    uint next_go = 0u;
    \\    if (was_alive != 0u && k < max_steps) {
    \\        uint tok = tok_in[0];
    \\        float c = conf_in[0];
    \\        tokens_out[k] = tok;
    \\        confs_out[k] = c;
    \\        state[1] = k + 1u;
    \\        if (k + 1u < max_steps) {
    \\            float p = precise::divide(1.0f, 1.0f + precise::exp(-c));
    \\            float cp = as_type<float>(state[2]) * p;
    \\            state[2] = as_type<uint>(cp);
    \\            bool bad_tok = (vocab_size != 0u && tok >= vocab_size);
    \\            bool stop = bad_tok || (as_type<uint>(c) & 0x7fffffffu) > 0x7f800000u || cp < cum_p_thr || (k >= 1u && p < step_p_thr);
    \\            next_go = stop ? 0u : 1u;
    \\        }
    \\        state[0] = next_go;
    \\    }
    \\    go_tg = next_go;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\for (uint i = tid; i < n_words; i += 256u) {
    \\    const uint at = k * n_words + i;
    \\    cond[at] = go_tg != 0u ? full[at] : 0u;
    \\}
;

/// Single-CB indirect-dispatch chain-confidence gate (Qwen4 `mtp_policy.mtpChainLogConf` parity):
/// `params` = `{ m_lo, m_hi, n_words, as_uint(tau_ln) }`.
/// Computes `sum = Σ min(0, confs[j])` (NaN poisons to `-INFINITY`), writes `count_out[0] = go ? m_hi : m_lo`,
/// and copies `full[0..n_words]` -> `cond[0..n_words]` iff `go != 0`.
pub const INDIRECT_GATE_CHAIN_SRC =
    \\const uint tid = thread_position_in_threadgroup.x;
    \\const uint m_lo = params[0];
    \\const uint m_hi = params[1];
    \\const uint n_words = params[2];
    \\const float tau_ln = as_type<float>(params[3]);
    \\threadgroup uint go_tg;
    \\if (tid == 0) {
    \\    float sum = 0.0f;
    \\    for (uint j = 0; j < m_lo; ++j) {
    \\        float c = confs[j];
    \\        if ((as_type<uint>(c) & 0x7fffffffu) > 0x7f800000u) {
    \\            sum = -INFINITY;
    \\            break;
    \\        }
    \\        sum += min(0.0f, c);
    \\    }
    \\    uint go = (m_hi > m_lo && sum >= tau_ln) ? 1u : 0u;
    \\    count_out[0] = go ? m_hi : m_lo;
    \\    go_tg = go;
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\for (uint i = tid; i < n_words; i += 256u) {
    \\    const uint at = i;
    \\    cond[at] = go_tg != 0u ? full[at] : 0u;
    \\}
;
