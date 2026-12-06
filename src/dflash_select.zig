//! GPU top-K + zero-sync greedy path selector kernels for DFlash2.
//!
//! Three kernels keep the DFlash2 draft→verify handoff entirely on GPU with zero
//! mid-round GPU→CPU synchronization:
//!   1. `sushi_dflash_topk_partial` + `sushi_dflash_topk_final`: two-stage batched
//!      exact top-K over `[1, M, V]` logits, returning `(ids [1, M, K] int32, vals [1, M, K] f32)`.
//!   2. `sushi_dflash_select_gpu`: 1-threadgroup greedy DFlash2 selector path trace over
//!      `(cands, unary, hp, pred_cb, succ_cb, anchor)` → `[1, M] int32` draft ids.
//!      Works with any trunk `lm_head` (STQ, BF16, affine, or coarse rerank logits).
//!   3. `sushi_dflash_rerank_select`: fused 1-launch affine trunk `lm_head` rescore of `RK`
//!      coarse candidates + exact top-K + codebook edge dot + greedy path trace (ported from
//!      mlx-serve#1537).
const std = @import("std");
const mlx = @import("mlx.zig");

pub const TOPK_TG: c_int = 256;
pub const TOPK_TILES: c_int = 64;
pub const TOPK_MIN_VOCAB: c_int = TOPK_TILES * TOPK_TG; // 16384
pub const TOPK_MAX_K: usize = 32;
pub const RERANK_SHORTLIST_K: usize = 32;

/// Order-preserving IEEE-754 float → uint32 ordinal where NaN maps to 0 (loses to
/// every finite value and -infinity), and its exact inverse.
pub const TOPK_ORDINAL_HEADER =
    \\inline uint sushi_dflash_ordinal(float v) {
    \\    if (isnan(v)) return 0u;
    \\    if (v == 0.0f) return 0x80000000u;
    \\    uint u = as_type<uint>(v);
    \\    return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
    \\}
    \\inline float sushi_dflash_unordinal(uint o) {
    \\    if (o == 0u) return -INFINITY;
    \\    uint u = (o & 0x80000000u) ? (o & 0x7FFFFFFFu) : (~o);
    \\    return as_type<float>(u);
    \\}
;

/// Stage 1: `TOPK_TILES` threadgroups per row partition `[0, RC)`; each emits its
/// local top-K as `(ordinal, index)` pairs into `[M, TILES * K]`.
/// Ties break to the LOWEST token index (matching CPU argmax / mlx-serve).
pub const TOPK_PARTIAL_SRC =
    \\const uint REAL_COUNT = (uint)RC;
    \\const uint K_VAL      = (uint)K;
    \\constexpr uint TG_SIZE   = 256;
    \\constexpr uint TILES     = 64;
    \\constexpr uint STRIDE    = TILES * TG_SIZE;
    \\const uint PER_THREAD    = (REAL_COUNT + STRIDE - 1u) / STRIDE;
    \\constexpr uint SIMD_SIZE = 32;
    \\constexpr uint NSIMD     = TG_SIZE / SIMD_SIZE;
    \\const uint PB            = (NSIMD * K_VAL) / SIMD_SIZE;
    \\
    \\uint tile = threadgroup_position_in_grid.x;
    \\uint row  = threadgroup_position_in_grid.y;
    \\uint tid  = thread_position_in_threadgroup.x;
    \\uint lane = thread_index_in_simdgroup;
    \\uint sg   = simdgroup_index_in_threadgroup;
    \\
    \\const device T* row_logits = logits + (size_t)row * REAL_COUNT;
    \\uint ord[32];
    \\uint idx[32];
    \\for (uint t = 0; t < PER_THREAD; ++t) { ord[t] = 0u; idx[t] = 0xFFFFFFFFu; }
    \\uint n = 0;
    \\for (uint i = tile * TG_SIZE + tid; i < REAL_COUNT; i += STRIDE) {
    \\    ord[n] = sushi_dflash_ordinal(float(row_logits[i]));
    \\    idx[n] = i;
    \\    n++;
    \\}
    \\
    \\threadgroup uint sc_ord[NSIMD * 32];
    \\threadgroup uint sc_idx[NSIMD * 32];
    \\
    \\uint taken = 0u;
    \\for (uint r = 0; r < K_VAL; ++r) {
    \\    uint bo = 0u, bi = 0xFFFFFFFFu, bs = 0xFFFFFFFFu;
    \\    for (uint t = 0; t < PER_THREAD; ++t) {
    \\        if ((taken & (1u << t)) != 0u) continue;
    \\        if (idx[t] == 0xFFFFFFFFu) continue;
    \\        if (bs == 0xFFFFFFFFu || ord[t] > bo || (ord[t] == bo && idx[t] < bi)) {
    \\            bo = ord[t]; bi = idx[t]; bs = t;
    \\        }
    \\    }
    \\    uint mo = simd_max(bo);
    \\    uint mi = simd_min((bs != 0xFFFFFFFFu && bo == mo) ? bi : 0xFFFFFFFFu);
    \\    if (bs != 0xFFFFFFFFu && bo == mo && bi == mi) {
    \\        taken |= (1u << bs);
    \\    }
    \\    if (lane == 0) {
    \\        sc_ord[sg * K_VAL + r] = mo;
    \\        sc_idx[sg * K_VAL + r] = mi;
    \\    }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\if (sg == 0) {
    \\    uint o2[8];
    \\    uint i2[8];
    \\    for (uint t = 0; t < PB; ++t) {
    \\        uint p = t * SIMD_SIZE + lane;
    \\        o2[t] = sc_ord[p];
    \\        i2[t] = sc_idx[p];
    \\    }
    \\    uint tk2 = 0u;
    \\    size_t out_base = ((size_t)row * TILES + tile) * K_VAL;
    \\    for (uint r = 0; r < K_VAL; ++r) {
    \\        uint bo = 0u, bi = 0xFFFFFFFFu, bs = 0xFFFFFFFFu;
    \\        for (uint t = 0; t < PB; ++t) {
    \\            if ((tk2 & (1u << t)) != 0u) continue;
    \\            if (i2[t] == 0xFFFFFFFFu) continue;
    \\            if (bs == 0xFFFFFFFFu || o2[t] > bo || (o2[t] == bo && i2[t] < bi)) {
    \\                bo = o2[t]; bi = i2[t]; bs = t;
    \\            }
    \\        }
    \\        uint mo = simd_max(bo);
    \\        uint mi = simd_min((bs != 0xFFFFFFFFu && bo == mo) ? bi : 0xFFFFFFFFu);
    \\        if (bs != 0xFFFFFFFFu && bo == mo && bi == mi) {
    \\            tk2 |= (1u << bs);
    \\        }
    \\        if (lane == 0) {
    \\            cand_ord[out_base + r] = mo;
    \\            cand_idx[out_base + r] = mi;
    \\        }
    \\    }
    \\}
;

/// Stage 2: one threadgroup per row reduces `TILES * K` candidates to the final
/// top-K `(ids int32, vals float32)` in descending order (ties to lowest index).
pub const TOPK_FINAL_SRC =
    \\const uint K_VAL         = (uint)K;
    \\constexpr uint TG_SIZE   = 256;
    \\constexpr uint TILES     = 64;
    \\const uint PER_THREAD    = (TILES * K_VAL) / TG_SIZE;
    \\constexpr uint SIMD_SIZE = 32;
    \\constexpr uint NSIMD     = TG_SIZE / SIMD_SIZE;
    \\const uint PB            = (NSIMD * K_VAL) / SIMD_SIZE;
    \\
    \\uint row  = threadgroup_position_in_grid.y;
    \\uint tid  = thread_position_in_threadgroup.x;
    \\uint lane = thread_index_in_simdgroup;
    \\uint sg   = simdgroup_index_in_threadgroup;
    \\
    \\size_t in_base = (size_t)row * (TILES * K_VAL);
    \\uint ord[8];
    \\uint idx[8];
    \\for (uint t = 0; t < PER_THREAD; ++t) {
    \\    uint p = t * TG_SIZE + tid;
    \\    ord[t] = cand_ord[in_base + p];
    \\    idx[t] = cand_idx[in_base + p];
    \\}
    \\
    \\threadgroup uint sc_ord[NSIMD * 32];
    \\threadgroup uint sc_idx[NSIMD * 32];
    \\
    \\uint taken = 0u;
    \\for (uint r = 0; r < K_VAL; ++r) {
    \\    uint bo = 0u, bi = 0xFFFFFFFFu, bs = 0xFFFFFFFFu;
    \\    for (uint t = 0; t < PER_THREAD; ++t) {
    \\        if ((taken & (1u << t)) != 0u) continue;
    \\        if (idx[t] == 0xFFFFFFFFu) continue;
    \\        if (bs == 0xFFFFFFFFu || ord[t] > bo || (ord[t] == bo && idx[t] < bi)) {
    \\            bo = ord[t]; bi = idx[t]; bs = t;
    \\        }
    \\    }
    \\    uint mo = simd_max(bo);
    \\    uint mi = simd_min((bs != 0xFFFFFFFFu && bo == mo) ? bi : 0xFFFFFFFFu);
    \\    if (bs != 0xFFFFFFFFu && bo == mo && bi == mi) {
    \\        taken |= (1u << bs);
    \\    }
    \\    if (lane == 0) {
    \\        sc_ord[sg * K_VAL + r] = mo;
    \\        sc_idx[sg * K_VAL + r] = mi;
    \\    }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\if (sg == 0) {
    \\    uint o2[8];
    \\    uint i2[8];
    \\    for (uint t = 0; t < PB; ++t) {
    \\        uint p = t * SIMD_SIZE + lane;
    \\        o2[t] = sc_ord[p];
    \\        i2[t] = sc_idx[p];
    \\    }
    \\    uint tk2 = 0u;
    \\    size_t out_base = (size_t)row * K_VAL;
    \\    for (uint r = 0; r < K_VAL; ++r) {
    \\        uint bo = 0u, bi = 0xFFFFFFFFu, bs = 0xFFFFFFFFu;
    \\        for (uint t = 0; t < PB; ++t) {
    \\            if ((tk2 & (1u << t)) != 0u) continue;
    \\            if (i2[t] == 0xFFFFFFFFu) continue;
    \\            if (bs == 0xFFFFFFFFu || o2[t] > bo || (o2[t] == bo && i2[t] < bi)) {
    \\                bo = o2[t]; bi = i2[t]; bs = t;
    \\            }
    \\        }
    \\        uint mo = simd_max(bo);
    \\        uint mi = simd_min((bs != 0xFFFFFFFFu && bo == mo) ? bi : 0xFFFFFFFFu);
    \\        if (bs != 0xFFFFFFFFu && bo == mo && bi == mi) {
    \\            tk2 |= (1u << bs);
    \\        }
    \\        if (lane == 0) {
    \\            out_ids[out_base + r] = (int)mi;
    \\            out_vals[out_base + r] = sushi_dflash_unordinal(mo);
    \\        }
    \\    }
    \\}
;

/// 1-threadgroup DFlash2 greedy path selector over pre-extracted top-K candidates
/// and unary logits: computes exact edge dot product against only the single chosen
/// predecessor per step and emits `[1, M]` int32 draft ids with zero host sync.
/// 1 threadgroup of `min(K, 16) * 32` threads (`K <= 32`).
pub const SELECT_GPU_SRC =
    \\uint sg   = simdgroup_index_in_threadgroup;
    \\uint lane = thread_index_in_simdgroup;
    \\const uint NSG = min((uint)K, 16u);
    \\threadgroup float sh_scores[32];
    \\threadgroup int shared_prev;
    \\
    \\for (uint t = 0; t < (uint)M; ++t) {
    \\    int prev = (t == 0) ? anchor[0] : shared_prev;
    \\    const device T* pc  = pred_cb + (size_t)prev * (uint)RANK;
    \\    const device T* hpt = hp      + (size_t)t    * (uint)RANK;
    \\    for (uint j = sg; j < (uint)K; j += NSG) {
    \\        int cand = cands[t * (uint)K + j];
    \\        const device T* scb = succ_cb + (size_t)cand * (uint)RANK;
    \\        float e_acc = 0.0f;
    \\        for (uint d = lane; d < (uint)RANK; d += 32) {
    \\            e_acc += float(pc[d]) * float(hpt[d]) * float(scb[d]);
    \\        }
    \\        float edge = simd_sum(e_acc);
    \\        if (lane == 0) sh_scores[j] = unary[t * (uint)K + j] + edge;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (sg == 0 && lane == 0) {
    \\        uint win = 0;
    \\        bool has_valid = false;
    \\        float best = -INFINITY;
    \\        for (uint j = 0; j < (uint)K; ++j) {
    \\            float v = sh_scores[j];
    \\            if (!isnan(v) && (!has_valid || v > best)) {
    \\                best = v;
    \\                win = j;
    \\                has_valid = true;
    \\            }
    \\        }
    \\        int tok = cands[t * (uint)K + win];
    \\        out_ids[t] = tok;
    \\        shared_prev = tok;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\}
;

/// Fused exact affine trunk `lm_head` rescore of `RK` coarse candidates + exact top-K
/// + DFlash2 selector edge dot + greedy path trace (mlx-serve#1537).
/// 1 threadgroup of `min(K, 16) * 32` threads (`K <= 32`, `RK <= 32`) so register-heavy
/// rescore stays well under Apple Silicon per-PSO `maxTotalThreadsPerThreadgroup`.
pub const RERANK_SELECT_SRC =
    \\uint sg   = simdgroup_index_in_threadgroup;
    \\uint lane = thread_index_in_simdgroup;
    \\const uint NSG = min((uint)K, 16u);
    \\threadgroup float sh_unary[32];
    \\threadgroup float sh_scores[32];
    \\threadgroup int sh_top[32];
    \\threadgroup float sh_top_u[32];
    \\threadgroup int shared_prev;
    \\const uint W_WORDS = ((uint)H * (uint)BITS) / 32u;
    \\const uint N_GRP   = (uint)H / (uint)GS;
    \\const uint MASK    = (1u << (uint)BITS) - 1u;
    \\
    \\for (uint t = 0; t < (uint)M; ++t) {
    \\    const device T* xt = x + (size_t)t * (uint)H;
    \\    for (uint cj = sg; cj < (uint)RK; cj += NSG) {
    \\        int cand = cands[t * (uint)RK + cj];
    \\        const device uint* lw = lm_w + (size_t)cand * W_WORDS;
    \\        const device T* ls    = lm_s + (size_t)cand * N_GRP;
    \\        const device T* lb    = lm_b + (size_t)cand * N_GRP;
    \\        float u_acc = 0.0f;
    \\        for (uint g = lane; g < N_GRP; g += 32) {
    \\            float sc = float(ls[g]);
    \\            float bi = float(lb[g]);
    \\            uint base_col = g * (uint)GS;
    \\            float g_dot = 0.0f;
    \\            float g_xsum = 0.0f;
    \\            for (uint i = 0; i < (uint)GS; ++i) {
    \\                uint col = base_col + i;
    \\                uint bit = col * (uint)BITS;
    \\                uint wi  = bit >> 5;
    \\                uint off = bit & 31u;
    \\                uint w0  = lw[wi];
    \\                uint q   = (off + (uint)BITS <= 32u ? (w0 >> off) : ((w0 >> off) | (lw[wi + 1] << (32u - off)))) & MASK;
    \\                float xv = float(xt[col]);
    \\                g_dot  += xv * float(q);
    \\                g_xsum += xv;
    \\            }
    \\            u_acc += sc * g_dot + bi * g_xsum;
    \\        }
    \\        float u = simd_sum(u_acc);
    \\        if (lane == 0) sh_unary[cj] = u;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    if (sg == 0 && lane == 0) {
    \\        uint used = 0;
    \\        for (uint out_i = 0; out_i < (uint)K; ++out_i) {
    \\            uint bi_idx = 0;
    \\            bool has_unused = false;
    \\            bool has_valid = false;
    \\            float bv = -INFINITY;
    \\            for (uint j = 0; j < (uint)RK; ++j) {
    \\                if (((used >> j) & 1u) != 0u) continue;
    \\                if (!has_unused) { bi_idx = j; has_unused = true; }
    \\                float v = sh_unary[j];
    \\                if (!isnan(v) && (!has_valid || v > bv)) {
    \\                    bv = v; bi_idx = j; has_valid = true;
    \\                }
    \\            }
    \\            used |= (1u << bi_idx);
    \\            sh_top[out_i] = cands[t * (uint)RK + bi_idx];
    \\            sh_top_u[out_i] = has_valid ? bv : -INFINITY;
    \\        }
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    int prev = (t == 0) ? anchor[0] : shared_prev;
    \\    const device T* pc  = pred_cb + (size_t)prev * (uint)RANK;
    \\    const device T* hpt = hp      + (size_t)t    * (uint)RANK;
    \\    for (uint j = sg; j < (uint)K; j += NSG) {
    \\        int cand = sh_top[j];
    \\        const device T* scb = succ_cb + (size_t)cand * (uint)RANK;
    \\        float e_acc = 0.0f;
    \\        for (uint d = lane; d < (uint)RANK; d += 32) {
    \\            e_acc += float(pc[d]) * float(hpt[d]) * float(scb[d]);
    \\        }
    \\        float edge = simd_sum(e_acc);
    \\        if (lane == 0) sh_scores[j] = sh_top_u[j] + edge;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    if (sg == 0 && lane == 0) {
    \\        uint win = 0;
    \\        bool has_valid = false;
    \\        float best = -INFINITY;
    \\        for (uint j = 0; j < (uint)K; ++j) {
    \\            float v = sh_scores[j];
    \\            if (!isnan(v) && (!has_valid || v > best)) {
    \\                best = v; win = j; has_valid = true;
    \\            }
    \\        }
    \\        int tok = sh_top[win];
    \\        out_ids[t] = tok;
    \\        shared_prev = tok;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\}
;

var topk_partial_kernel: ?mlx.mlx_fast_metal_kernel = null;
var topk_final_kernel: ?mlx.mlx_fast_metal_kernel = null;
var select_gpu_kernel: ?mlx.mlx_fast_metal_kernel = null;
var rerank_select_kernel: ?mlx.mlx_fast_metal_kernel = null;

pub const TopKResult = struct {
    ids: mlx.mlx_array, // [1, M, K] int32
    vals: mlx.mlx_array, // [1, M, K] float32

    pub fn deinit(self: *TopKResult) void {
        _ = mlx.mlx_array_free(self.ids);
        _ = mlx.mlx_array_free(self.vals);
    }
};

/// Batched exact GPU top-K per row over `[1, M, V]` logits.
/// Returns `null` when the shape/dtype/stream is not eligible (caller falls back to argpartition).
pub fn topKRows(logits: mlx.mlx_array, k: usize, s: mlx.mlx_stream) !?TopKResult {
    if (!mlx.streamIsGpu(s)) return null;
    if (k != 16 and k != 32) return null; // PB = (8*K)/32 and PER_THREAD = (64*K)/256 must be exact
    const dt = mlx.mlx_array_dtype(logits);
    if (dt != .bfloat16 and dt != .float32 and dt != .float16) return null;
    const sh = mlx.getShape(logits);
    if (sh.len != 3 or sh[0] != 1 or sh[1] <= 0) return null;
    const m = sh[1];
    const vocab = sh[2];
    if (vocab < TOPK_MIN_VOCAB) return null;
    const per_thread = @divTrunc(vocab + TOPK_MIN_VOCAB - 1, TOPK_MIN_VOCAB);
    if (per_thread > 32) return null;

    const k_c: c_int = @intCast(k);
    const p_kern = topk_partial_kernel orelse blk: {
        const ins = [_][*:0]const u8{"logits"};
        const outs = [_][*:0]const u8{ "cand_ord", "cand_idx" };
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const kn = mlx.mlx_fast_metal_kernel_new("sushi_dflash_topk_partial", iv, ov, TOPK_PARTIAL_SRC, TOPK_ORDINAL_HEADER, true, false);
        if (kn.ctx == null) return error.MetalKernelCompileFailed;
        topk_partial_kernel = kn;
        break :blk kn;
    };
    const f_kern = topk_final_kernel orelse blk: {
        const ins = [_][*:0]const u8{ "cand_ord", "cand_idx" };
        const outs = [_][*:0]const u8{ "out_ids", "out_vals" };
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const kn = mlx.mlx_fast_metal_kernel_new("sushi_dflash_topk_final", iv, ov, TOPK_FINAL_SRC, TOPK_ORDINAL_HEADER, true, false);
        if (kn.ctx == null) return error.MetalKernelCompileFailed;
        topk_final_kernel = kn;
        break :blk kn;
    };

    // Stage 1: [M, TILES * K] uint32 ordinals + indices.
    var cand_ord = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cand_ord);
    var cand_idx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(cand_idx);
    {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        const cshape = [_]c_int{ m, TOPK_TILES * k_c };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &cshape, 2, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &cshape, 2, .uint32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, TOPK_TILES * TOPK_TG, m, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, TOPK_TG, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RC", vocab));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", k_c));
        const iv = mlx.mlx_vector_array_new_data(&.{logits}, 1);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, p_kern, iv, cfg, s));
        try mlx.check(mlx.mlx_vector_array_get(&cand_ord, ov, 0));
        try mlx.check(mlx.mlx_vector_array_get(&cand_idx, ov, 1));
    }

    // Stage 2: [1, M, K] int32 ids + [1, M, K] float32 values.
    var out_ids = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_ids);
    var out_vals = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_vals);
    {
        const cfg = mlx.mlx_fast_metal_kernel_config_new();
        defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
        const oshape = [_]c_int{ 1, m, k_c };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &oshape, 3, .int32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &oshape, 3, .float32));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, TOPK_TG, m, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, TOPK_TG, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", k_c));
        const iv = mlx.mlx_vector_array_new_data(&.{ cand_ord, cand_idx }, 2);
        defer _ = mlx.mlx_vector_array_free(iv);
        var ov = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ov);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, f_kern, iv, cfg, s));
        try mlx.check(mlx.mlx_vector_array_get(&out_ids, ov, 0));
        try mlx.check(mlx.mlx_vector_array_get(&out_vals, ov, 1));
    }
    return .{ .ids = out_ids, .vals = out_vals };
}

/// 1-TG GPU greedy path selector from `(cands [1, M, K] int32, unary [1, M, K] f32)` → `[1, M] int32`.
pub fn selectGpuApply(
    cands: mlx.mlx_array,
    unary: mlx.mlx_array,
    hp: mlx.mlx_array,
    pred_cb: mlx.mlx_array,
    succ_cb: mlx.mlx_array,
    anchor: mlx.mlx_array,
    m: usize,
    k: usize,
    rank: c_int,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    std.debug.assert(k > 0 and k <= TOPK_MAX_K);
    const cb_dt = mlx.mlx_array_dtype(pred_cb);
    if (cb_dt != .bfloat16 and cb_dt != .float16 and cb_dt != .float32) return error.SelectDtypeMismatch;
    if (mlx.mlx_array_dtype(succ_cb) != cb_dt) return error.SelectDtypeMismatch;
    if (mlx.mlx_array_dtype(cands) != .int32 or mlx.mlx_array_dtype(unary) != .float32 or mlx.mlx_array_dtype(anchor) != .int32) return error.SelectDtypeMismatch;
    var hp_cast: mlx.mlx_array = .{ .ctx = null };
    defer if (hp_cast.ctx != null) {
        _ = mlx.mlx_array_free(hp_cast);
    };
    const hp_in = if (mlx.mlx_array_dtype(hp) == cb_dt) hp else blk: {
        hp_cast = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&hp_cast, hp, cb_dt, s));
        break :blk hp_cast;
    };

    const kern = select_gpu_kernel orelse blk: {
        const ins = [_][*:0]const u8{ "cands", "unary", "hp", "pred_cb", "succ_cb", "anchor" };
        const outs = [_][*:0]const u8{"out_ids"};
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const kn = mlx.mlx_fast_metal_kernel_new("sushi_dflash_select_gpu", iv, ov, SELECT_GPU_SRC, "", true, false);
        if (kn.ctx == null) return error.MetalKernelCompileFailed;
        select_gpu_kernel = kn;
        break :blk kn;
    };
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const m_c: c_int = @intCast(m);
    const k_c: c_int = @intCast(k);
    const tg: c_int = @as(c_int, @min(k_c, 16)) * 32;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, m_c }, 2, .int32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tg, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", cb_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "M", m_c));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "K", k_c));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, "RANK", rank));

    const ins = [_]mlx.mlx_array{ cands, unary, hp_in, pred_cb, succ_cb, anchor };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var out_ids = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_ids);
    try mlx.check(mlx.mlx_vector_array_get(&out_ids, ov, 0));
    return out_ids;
}

/// Fused 1-launch affine trunk `lm_head` rescore of `rk` coarse candidates + exact top-`k`
/// + codebook edge dot + greedy path trace into `[1, m]` int32.
pub fn rerankSelectApply(
    x: mlx.mlx_array,
    hp: mlx.mlx_array,
    cands: mlx.mlx_array,
    lm_w: mlx.mlx_array,
    lm_s: mlx.mlx_array,
    lm_b: mlx.mlx_array,
    pred_cb: mlx.mlx_array,
    succ_cb: mlx.mlx_array,
    anchor: mlx.mlx_array,
    m: usize,
    k: usize,
    rk: usize,
    hidden: c_int,
    rank: c_int,
    bits: u32,
    gs: u32,
    s: mlx.mlx_stream,
) !mlx.mlx_array {
    std.debug.assert(k > 0 and k <= TOPK_MAX_K and rk >= k and rk <= RERANK_SHORTLIST_K);
    const dt = mlx.mlx_array_dtype(x);
    if (dt != .bfloat16 and dt != .float16 and dt != .float32) return error.RerankSelectDtypeMismatch;
    if (mlx.mlx_array_dtype(hp) != dt or
        mlx.mlx_array_dtype(lm_s) != dt or
        mlx.mlx_array_dtype(lm_b) != dt or
        mlx.mlx_array_dtype(pred_cb) != dt or
        mlx.mlx_array_dtype(succ_cb) != dt or
        mlx.mlx_array_dtype(cands) != .int32 or
        mlx.mlx_array_dtype(lm_w) != .uint32 or
        mlx.mlx_array_dtype(anchor) != .int32)
    {
        return error.RerankSelectDtypeMismatch;
    }
    const kern = rerank_select_kernel orelse blk: {
        const ins = [_][*:0]const u8{ "x", "hp", "cands", "lm_w", "lm_s", "lm_b", "pred_cb", "succ_cb", "anchor" };
        const outs = [_][*:0]const u8{"out_ids"};
        const iv = mlx.mlx_vector_string_new_data(&ins, ins.len);
        defer _ = mlx.mlx_vector_string_free(iv);
        const ov = mlx.mlx_vector_string_new_data(&outs, outs.len);
        defer _ = mlx.mlx_vector_string_free(ov);
        const kn = mlx.mlx_fast_metal_kernel_new("sushi_dflash_rerank_select", iv, ov, RERANK_SELECT_SRC, "", true, false);
        if (kn.ctx == null) return error.MetalKernelCompileFailed;
        rerank_select_kernel = kn;
        break :blk kn;
    };
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    const m_c: c_int = @intCast(m);
    const k_c: c_int = @intCast(k);
    const rk_c: c_int = @intCast(rk);
    const tg: c_int = @as(c_int, @min(k_c, 16)) * 32;
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{ 1, m_c }, 2, .int32));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, tg, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, tg, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(cfg, "T", dt));
    inline for (.{ .{ "M", m_c }, .{ "K", k_c }, .{ "RK", rk_c }, .{ "H", hidden }, .{ "RANK", rank }, .{ "BITS", @as(c_int, @intCast(bits)) }, .{ "GS", @as(c_int, @intCast(gs)) } }) |kv| {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(cfg, kv[0], kv[1]));
    }
    const ins = [_]mlx.mlx_array{ x, hp, cands, lm_w, lm_s, lm_b, pred_cb, succ_cb, anchor };
    const iv = mlx.mlx_vector_array_new_data(&ins, ins.len);
    defer _ = mlx.mlx_vector_array_free(iv);
    var ov = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(ov);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, kern, iv, cfg, s));
    var out_ids = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out_ids);
    try mlx.check(mlx.mlx_vector_array_get(&out_ids, ov, 0));
    return out_ids;
}

const testing = std.testing;

test "dflash_select: batched GPU topKRows matches exact sorted top-K (K=16 and K=32, ties & NaN)" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    const M: usize = 3;
    const V: usize = 20000;
    const host = try a.alloc(f32, M * V);
    defer a.free(host);
    var prng = std.Random.DefaultPrng.init(1337);
    const rng = prng.random();
    for (host) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 5.0;
    // Plant deterministic peaks, ties, and NaNs.
    host[0 * V + 100] = 50.0;
    host[0 * V + 50] = 50.0; // tie with 100 → lower index 50 wins
    host[0 * V + 9999] = std.math.nan(f32);
    host[1 * V + 19999] = 42.0;
    host[2 * V + 0] = 100.0;

    const raw = try mlx.newData(host.ptr, &[_]c_int{ 1, M, V }, .float32);
    defer _ = mlx.mlx_array_free(raw);
    var bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bf);
    try mlx.check(mlx.mlx_astype(&bf, raw, .bfloat16, s));
    var bf_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bf_f32);
    try mlx.check(mlx.mlx_astype(&bf_f32, bf, .float32, s));
    try mlx.check(mlx.mlx_array_eval(bf_f32));
    const qvals = mlx.mlx_array_data_float32(bf_f32).?[0 .. M * V];

    inline for (.{ @as(usize, 16), @as(usize, 32) }) |K| {
        var res = (try topKRows(bf, K, s)) orelse return error.ExpectedTopK;
        defer res.deinit();
        try mlx.check(mlx.mlx_array_eval(res.ids));
        try mlx.check(mlx.mlx_array_eval(res.vals));
        const got_ids = mlx.mlx_array_data_int32(res.ids).?[0 .. M * K];
        const got_vals = mlx.mlx_array_data_float32(res.vals).?[0 .. M * K];

        for (0..M) |r| {
            // Compute exact reference top-K by selection.
            var used = try a.alloc(bool, V);
            defer a.free(used);
            @memset(used, false);
            for (0..K) |j| {
                var best_i: usize = 0;
                var best_v: f32 = -std.math.inf(f32);
                var has = false;
                for (0..V) |i| {
                    if (used[i]) continue;
                    const v = qvals[r * V + i];
                    if (std.math.isNan(v)) continue;
                    if (!has or v > best_v) {
                        best_v = v;
                        best_i = i;
                        has = true;
                    }
                }
                used[best_i] = true;
                try testing.expectEqual(@as(i32, @intCast(best_i)), got_ids[r * K + j]);
                try testing.expectEqual(best_v, got_vals[r * K + j]);
            }
        }
    }
}

test "dflash_select: selectGpuApply and rerankSelectApply match CPU exact greedy trace" {
    if (mlx.noGpuBackend()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    const M: usize = 4;
    const V: usize = 32;
    const K: usize = 16;
    const RK: usize = 32;
    const H: usize = 128;
    const RANK: usize = 64;
    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();

    var w_f32: [V * H]f32 = undefined;
    for (&w_f32) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.2;
    const w_raw = try mlx.newData(&w_f32, &[_]c_int{ V, H }, .float32);
    defer _ = mlx.mlx_array_free(w_raw);
    var w_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w_bf);
    try mlx.check(mlx.mlx_astype(&w_bf, w_raw, .bfloat16, s));
    var qparts = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(qparts);
    try mlx.check(mlx.mlx_quantize(&qparts, w_bf, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(6), "affine", .{}, s));
    var lm_w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lm_w);
    var lm_s = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lm_s);
    var lm_b = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(lm_b);
    try mlx.check(mlx.mlx_vector_array_get(&lm_w, qparts, 0));
    try mlx.check(mlx.mlx_vector_array_get(&lm_s, qparts, 1));
    try mlx.check(mlx.mlx_vector_array_get(&lm_b, qparts, 2));

    var x_f32: [M * H]f32 = undefined;
    for (&x_f32) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.5;
    const x_raw = try mlx.newData(&x_f32, &[_]c_int{ 1, M, H }, .float32);
    defer _ = mlx.mlx_array_free(x_raw);
    var x_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x_bf);
    try mlx.check(mlx.mlx_astype(&x_bf, x_raw, .bfloat16, s));

    var logits = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(logits);
    try mlx.check(mlx.mlx_quantized_matmul(&logits, x_bf, lm_w, lm_s, lm_b, true, mlx.mlx_optional_int.some(64), mlx.mlx_optional_int.some(6), "affine", s));
    var logits_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(logits_f32);
    try mlx.check(mlx.mlx_astype(&logits_f32, logits, .float32, s));
    try mlx.check(mlx.mlx_array_eval(logits_f32));
    const lg = mlx.mlx_array_data_float32(logits_f32).?[0 .. M * V];

    var pred_f: [V * RANK]f32 = undefined;
    var succ_f: [V * RANK]f32 = undefined;
    var hp_f: [M * RANK]f32 = undefined;
    for (&pred_f) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.3;
    for (&succ_f) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.3;
    for (&hp_f) |*v| v.* = (rng.float(f32) * 2.0 - 1.0) * 0.3;
    const pred_raw = try mlx.newData(&pred_f, &[_]c_int{ V, RANK }, .float32);
    defer _ = mlx.mlx_array_free(pred_raw);
    var pred_cb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(pred_cb);
    try mlx.check(mlx.mlx_astype(&pred_cb, pred_raw, .bfloat16, s));
    const succ_raw = try mlx.newData(&succ_f, &[_]c_int{ V, RANK }, .float32);
    defer _ = mlx.mlx_array_free(succ_raw);
    var succ_cb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(succ_cb);
    try mlx.check(mlx.mlx_astype(&succ_cb, succ_raw, .bfloat16, s));
    const hp_raw = try mlx.newData(&hp_f, &[_]c_int{ 1, M, RANK }, .float32);
    defer _ = mlx.mlx_array_free(hp_raw);
    var hp_bf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(hp_bf);
    try mlx.check(mlx.mlx_astype(&hp_bf, hp_raw, .bfloat16, s));

    // Read bf16-rounded codebooks/hp for exact CPU reference.
    var p32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(p32);
    var s32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(s32);
    var h32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(h32);
    try mlx.check(mlx.mlx_astype(&p32, pred_cb, .float32, s));
    try mlx.check(mlx.mlx_astype(&s32, succ_cb, .float32, s));
    try mlx.check(mlx.mlx_astype(&h32, hp_bf, .float32, s));
    try mlx.check(mlx.mlx_array_eval(p32));
    try mlx.check(mlx.mlx_array_eval(s32));
    try mlx.check(mlx.mlx_array_eval(h32));
    const pc_ref = mlx.mlx_array_data_float32(p32).?[0 .. V * RANK];
    const sc_ref = mlx.mlx_array_data_float32(s32).?[0 .. V * RANK];
    const hp_ref = mlx.mlx_array_data_float32(h32).?[0 .. M * RANK];

    // Exact top-K per row and CPU greedy trace.
    var top_ids: [M * K]i32 = undefined;
    var top_u: [M * K]f32 = undefined;
    var cpu_want: [M]i32 = undefined;
    var prev: usize = 5;
    for (0..M) |t| {
        var used: [V]bool = @splat(false);
        for (0..K) |j| {
            var bi: usize = 0;
            var bv: f32 = -std.math.inf(f32);
            for (0..V) |v| {
                if (!used[v] and lg[t * V + v] > bv) {
                    bv = lg[t * V + v];
                    bi = v;
                }
            }
            used[bi] = true;
            top_ids[t * K + j] = @intCast(bi);
            top_u[t * K + j] = bv;
        }
        var best_sc: f32 = -std.math.inf(f32);
        var best_tok: i32 = top_ids[t * K];
        for (0..K) |j| {
            const cand: usize = @intCast(top_ids[t * K + j]);
            var edge: f32 = 0;
            for (0..RANK) |d| edge += pc_ref[prev * RANK + d] * hp_ref[t * RANK + d] * sc_ref[cand * RANK + d];
            const sc = top_u[t * K + j] + edge;
            if (sc > best_sc) {
                best_sc = sc;
                best_tok = top_ids[t * K + j];
            }
        }
        cpu_want[t] = best_tok;
        prev = @intCast(best_tok);
    }

    const aid: i32 = 5;
    const aid_arr = try mlx.newData(&aid, &[_]c_int{1}, .int32);
    defer _ = mlx.mlx_array_free(aid_arr);

    // 1. selectGpuApply
    const cands_k = try mlx.newData(&top_ids, &[_]c_int{ 1, M, K }, .int32);
    defer _ = mlx.mlx_array_free(cands_k);
    const unary_k = try mlx.newData(&top_u, &[_]c_int{ 1, M, K }, .float32);
    defer _ = mlx.mlx_array_free(unary_k);
    const gpu1 = try selectGpuApply(cands_k, unary_k, hp_bf, pred_cb, succ_cb, aid_arr, M, K, RANK, s);
    defer _ = mlx.mlx_array_free(gpu1);
    try mlx.check(mlx.mlx_array_eval(gpu1));
    try testing.expectEqualSlices(i32, &cpu_want, mlx.mlx_array_data_int32(gpu1).?[0..M]);

    // 2. rerankSelectApply (shortlist = all 32 vocab ids)
    var cands_rk: [M * RK]i32 = undefined;
    for (0..M) |t| for (0..RK) |j| {
        cands_rk[t * RK + j] = @intCast(j);
    };
    const cands_all = try mlx.newData(&cands_rk, &[_]c_int{ 1, M, RK }, .int32);
    defer _ = mlx.mlx_array_free(cands_all);
    const gpu2 = try rerankSelectApply(x_bf, hp_bf, cands_all, lm_w, lm_s, lm_b, pred_cb, succ_cb, aid_arr, M, K, RK, H, RANK, 6, 64, s);
    defer _ = mlx.mlx_array_free(gpu2);
    try mlx.check(mlx.mlx_array_eval(gpu2));
    try testing.expectEqualSlices(i32, &cpu_want, mlx.mlx_array_data_int32(gpu2).?[0..M]);
}
