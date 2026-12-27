const trunk_mod = @import("../trunk.zig");
const arch_msl = @import("msl.zig");
const QsaCfgCache = trunk_mod.QsaCfgCache;
const qwen4_common = @import("qwen4_common.zig");
const qwen4_state = @import("qwen4_state.zig");
const rep_stage = @import("../rep_stage.zig");
const model = @import("../model.zig");
const trunk_helpers_test = @import("../trunk_helpers_test.zig");
const ssm_cache = @import("../ssm_cache.zig");
const fixed_ring = @import("../tensor/plan/fixed_ring.zig");
const std = @import("std");
const gdn_decode = @import("gdn_decode.zig");
const mlx = @import("../tensor.zig");
const log = @import("../log.zig");
const trunk_stq = @import("../trunk_stq.zig");
const linear_mod = @import("../linear.zig");
const Linear = linear_mod.Linear;
const PreQuantPlan = linear_mod.PreQuantPlan;
const PreQuantActivation = linear_mod.PreQuantActivation;
const affine_int8 = @import("../affine_int8_nax.zig");
const fp8_int8 = @import("../fp8_int8_nax.zig");
const nax_gate = @import("../nax_gate.zig");
const bindLinears = @import("../layer_weights.zig").bindLinears;
const sushi_trellis = @import("sushi_trellis");
const testing = std.testing;
const test_support = @import("../test_support.zig");
const expectError = @import("../test_expect.zig").expectError;
const attn256MaxDiff = test_support.attn256MaxDiff;
const attn256RandBf16 = test_support.attn256RandBf16;
const attn256RandBf16Scaled = test_support.attn256RandBf16Scaled;
const bf16Trunc = test_support.bf16Trunc;
const evalToF32 = test_support.evalToF32;
const qkvExpectBitsEqual = test_support.qkvExpectBitsEqual;
/// The widest verify block whose rows keep their decode tick's arithmetic: a trellis trunk's linears keep a row's
/// one-row arm only to `exactRowsMax` rows (`16` NAX, `8` SIMD); an affine trunk's, at every width.
pub const verifyRowsMax = qwen4_state.Ctx.verifyRowsMax;

const GDN_KERNEL_HEADER = trunk_mod.GDN_KERNEL_HEADER;
const KVCache = trunk_mod.KVCache;
const LinearAttnWeights = trunk_mod.LinearAttnWeights;
const SSMCacheEntry = trunk_mod.SSMCacheEntry;
const Trunk = trunk_mod.Trunk;
const GdnProj = Trunk.GdnProj;
const GdnVerifyInputs = Trunk.GdnVerifyInputs;
const PREFILL_EVAL_MIN_SEQ = Trunk.PREFILL_EVAL_MIN_SEQ;
const bf16Scalar = trunk_mod.bf16Scalar;
const compactConvStateEnabled = trunk_mod.compactConvStateEnabled;
const conv1dExpectBitEqual = trunk_helpers_test.conv1dExpectBitEqual;
const diagEnvOnCached = trunk_mod.diagEnvOnCached;
const getGdnKernel = trunk_mod.getGdnKernel;
const getGdnKernelFor = trunk_mod.getGdnKernelFor;
const materializedOwnedCopy = trunk_mod.materializedOwnedCopy;
const qwen4Standin = qwen4_common.qwen4Standin;
const ssmFreeSpecCapture = trunk_mod.ssmFreeSpecCapture;
const ssmRollbackFromCapture = trunk_mod.ssmRollbackFromCapture;
const standinRef = trunk_mod.standinRef;

pub fn getGdnKernelSeq(vector_gate: bool) !mlx.mlx_fast_metal_kernel {
    return if (vector_gate) getGdnKernelFor(true, true) else getGdnKernelFor(false, true);
}

// ── GatedDeltaNet blocked-seq PREFILL kernel ──
// Port of oMLX's `gated_delta_blocked_seq` (custom_kernels/qwen35_prefill/
// gdn.py, Apache-2.0, oMLX by jundot — keep this provenance chain). Same
// EXACT recurrence as GDN_KERNEL_SOURCE — no chunked/WY reformulation —
// restructured for Apple-GPU efficiency: k/q/v staged into threadgroup
// memory in TB-token blocks with coalesced cooperative loads (the stock
// kernel re-reads k/q from device once per (Dv/4)-slice threadgroup => 32x
// redundant traffic, ~13 GB per 16K-token layer), state register-resident
// as (dv row, 16-wide d segment) fragments, and the k·state / q·state
// contractions reduced across the 8 segment-threads of a dv row via
// simd_shuffle_down — no threadgroup barriers in the hot token loop. Their
// measurement: 14.9 ms vs 29.7 ms per layer @16K = ~2x over the stock
// kernel shape; 48 of the 27B's 64 layers are GDN.
// Geometry contract (checked by gdnBlockedEligible): Dk == 128 exactly
// (8 threads x 16-wide fragments), Dv % 32 == 0 (DB=32 dv rows per
// threadgroup). Anything else — and decode (T==1), PLD/MTP verify, and the
// per-position-state capture path — stays on the stock kernels.
// Block size 32 for bf16 — Metal's 32 KiB threadgroup limit governs,
// and it is a function of the INPUT WIDTH, not a constant: fp32 activations
// stage twice the bytes and clamp to 16 via gdnBlockTFor. GDN inputs are NOT
// always bf16 — an f16 checkpoint promotes its activations to f32.

/// Test seam: false takes the stock recurrence for every prefill width.
pub var gdn_blocked_override: ?bool = null;

pub fn gdnBlockedEnabled() bool {
    return gdn_blocked_override orelse true;
}

/// Prefill-width floor for the blocked kernel (mirrors oMLX's OMLX_GDN_MIN_T
/// default). Below this the per-token stock kernel wins on launch overhead.
pub const GDN_BLOCKED_MIN_T: c_int = 64;

/// Pure routing predicate: geometry + width gate for the blocked-seq kernel.
pub fn gdnBlockedEligible(seq_len: c_int, dk: c_int, dv: c_int, num_k_heads: c_int, num_v_heads: c_int) bool {
    if (seq_len < GDN_BLOCKED_MIN_T) return false;
    if (dk != 128) return false;
    if (dv < 32 or @rem(dv, 32) != 0) return false;
    if (num_k_heads <= 0 or num_v_heads <= 0 or @rem(num_v_heads, num_k_heads) != 0) return false;
    return true;
}

/// Metal's threadgroup memory budget per threadgroup on Apple GPUs. The
/// blocked kernel stages k/q/v in threadgroup memory, so this is a HARD cap on
/// TB x input width — exceed it and the kernel does not compile.
const METAL_TG_BYTES: usize = 32 * 1024;

/// Threadgroup bytes the blocked kernel stages per TB-token block:
/// `k_s`+`q_s` [TB][Dk+8] and `v_s` [TB][DB+8] at the input width, plus the
/// `g_s`/`b_s` [TB] f32 rows. Mirrors the declarations in
/// GDN_KERNEL_BLOCKED_BODY — change one, change the other.
pub fn gdnBlockedTgBytes(tb: u32, dk: c_int, in_elem_size: usize) usize {
    const DB: usize = 32; // dv rows per threadgroup
    const t: usize = tb;
    const k: usize = @intCast(dk);
    return t * (2 * (k + 8) * in_elem_size + (DB + 8) * in_elem_size + 2 * @sizeOf(f32));
}

/// Largest supported block size <= `requested` whose staging fits the budget
/// at this input width, or null when even the smallest does not (decline the
/// blocked route and stay on the stock kernel).
///
/// The width is NOT a constant: bf16 and f16 checkpoints stage 2 bytes and
/// keep the requested size, but an f16 checkpoint promotes its activations to
/// f32 (f16 (x) f32-scalar -> f32), and at 4 bytes TB=32 needs 40 KiB. Block
/// size and input dtype are therefore ONE decision — picking them apart is how
/// a valid-looking config produces a kernel that cannot compile.
pub fn gdnBlockTFor(requested: u32, dk: c_int, in_elem_size: usize) ?u32 {
    var best: ?u32 = null;
    for (GDN_BLOCKED_TBS) |cand| {
        if (cand > requested) continue;
        if (gdnBlockedTgBytes(cand, dk, in_elem_size) > METAL_TG_BYTES) continue;
        if (best == null or cand > best.?) best = cand;
    }
    return best;
}

const GDN_BLOCKED_TBS = [_]u32{ 16, 32, 48 };
var gdn_blocked_cached: [GDN_BLOCKED_TBS.len]?mlx.mlx_fast_metal_kernel = @splat(null);
const GDN_BLOCK_T: u32 = 32;

// Body of the blocked-seq kernel; the `constexpr int TB = N;` line is
// prepended per block size by gdnBlockedSource (one cached kernel per TB,
// DISTINCT names — two specializations sharing a name bind the wrong binary).
// Faithful transcription of oMLX's _KERNEL_S_SRC with one generalization:
// state loads/stores go through vec<StT,4> (theirs hard-codes float4 — their
// state is fp32, ours rides the bf16 ssm_state buffer exactly like the stock
// kernel, so cross-chunk behavior is unchanged).

pub const gdnBlockedSource = arch_msl.qgdn.gdnBlockedSource;

fn getGdnKernelBlocked(tb: u32) !mlx.mlx_fast_metal_kernel {
    inline for (GDN_BLOCKED_TBS, 0..) |cand, i| {
        if (cand == tb) {
            if (gdn_blocked_cached[i]) |k| return k;
            const input_names = [_][*:0]const u8{ "q", "k", "v", "g", "beta", "state_in", "T" };
            const output_names = [_][*:0]const u8{ "y", "state_out" };
            const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
            defer _ = mlx.mlx_vector_string_free(in_vec);
            const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
            defer _ = mlx.mlx_vector_string_free(out_vec);
            const kernel = mlx.mlx_fast_metal_kernel_new(
                std.fmt.comptimePrint("gated_delta_blocked_tb{d}", .{cand}),
                in_vec,
                out_vec,
                gdnBlockedSource(cand),
                "",
                true,
                false,
            );
            if (kernel.ctx == null) return error.MetalKernelCompileFailed;
            gdn_blocked_cached[i] = kernel;
            return kernel;
        }
    }
    return error.UnsupportedGdnBlockT;
}

pub const GdnRoute = enum { stock, blocked, pipelined };

var gdn_pipelined_cached: ?mlx.mlx_fast_metal_kernel = null;

fn gdnPipelinedEnabled(model_type: []const u8) bool {
    return std.mem.eql(u8, model_type, "qwen4_exp") or std.mem.eql(u8, model_type, "qwen4_moe");
}

fn getGdnKernelPipelined() !mlx.mlx_fast_metal_kernel {
    if (gdn_pipelined_cached) |k| return k;
    const input_names = [_][*:0]const u8{ "q", "k", "v", "g", "beta", "state_in", "T" };
    const output_names = [_][*:0]const u8{ "y", "state_out" };
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new("gated_delta_pipelined_tb12", in_vec, out_vec, @embedFile("../kernels/gdn_pipelined.metal"), "", true, false);
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    gdn_pipelined_cached = kernel;
    return kernel;
}

pub fn gdnRouteKernel(route: GdnRoute, tb: u32, vector_gate: bool) !mlx.mlx_fast_metal_kernel {
    return switch (route) {
        .stock => getGdnKernel(vector_gate),
        .blocked => getGdnKernelBlocked(tb),
        .pipelined => getGdnKernelPipelined(),
    };
}

pub fn gdnSetGrid(config: mlx.mlx_fast_metal_kernel_config, route: GdnRoute, dv: c_int, hv: c_int, batch: c_int) !void {
    switch (route) {
        .stock => {
            // Grid: (32, Dv, B*Hv) threads; threadgroup: (32, 4, 1). Matches mlx-lm.
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, 32, dv, batch * hv));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 32, 4, 1));
        },
        .blocked => {
            // Grid: (256*(Dv/32), Hv, B) threads; threadgroup (256,1,1).
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, 256 * @divExact(dv, 32), hv, batch));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 256, 1, 1));
        },
        .pipelined => {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, 128 * @divExact(dv, 16), hv, batch));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 128, 1, 1));
        },
    }
}

const GdnPrefillRoute = struct { route: GdnRoute, tb: u32 = 0 };

pub fn gdnPrefillRoute(model_type: []const u8, seq_len: c_int, dk: c_int, dv: c_int, num_k_heads: c_int, num_v_heads: c_int, vector_gate: bool, in_itemsize: usize) GdnPrefillRoute {
    if (vector_gate or !gdnBlockedEnabled() or !gdnBlockedEligible(seq_len, dk, dv, num_k_heads, num_v_heads)) return .{ .route = .stock };
    const tb = gdnBlockTFor(GDN_BLOCK_T, dk, in_itemsize) orelse return .{ .route = .stock };
    return .{ .route = if (gdnPipelinedEnabled(model_type)) .pipelined else .blocked, .tb = tb };
}

pub var gdn_batched_logged: bool = false;

/// MoE routing chain (negate→argpartition→slice→softmax→take→sum→expand→divide).
/// Free-function variant of `Trunk.moeRoutingUncompiled` so unit tests can
/// exercise the pure subgraph without constructing a full Trunk. Returns
/// owned `inds` (int32, [..., k]) and `norm_scores` (bf16, [..., k]) — caller
/// must free both.
/// GatedDeltaNet gating chain: g = exp(-exp(A_log) * softplus(a + dt_bias)),
/// computed in float32 for stability and returned as `gate_dtype` (an f32 gate also adds
/// a + dt_bias in f32, as the HF reference does). Mirrors mlx-lm's `compute_g` (which is
/// Pure GatedDeltaNet gating chain: g = exp(-exp(A_log) * softplus(a + dt_bias)).
/// Returns owned array.
pub fn gdnGateChain(A_log: mlx.mlx_array, a: mlx.mlx_array, dt_bias: mlx.mlx_array, gate_dtype: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    var A_log_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(A_log_f32);
    try mlx.check(mlx.mlx_astype(&A_log_f32, A_log, .float32, s));
    var exp_A = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(exp_A);
    try mlx.check(mlx.mlx_exp(&exp_A, A_log_f32, s));

    // softplus(a + dt_bias) = log1p(exp(a + dt_bias))
    var a_plus_dt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a_plus_dt);
    var a_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a_f32);
    if (gate_dtype == .float32) {
        var a_wide = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(a_wide);
        var dt_wide = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(dt_wide);
        try mlx.check(mlx.mlx_astype(&a_wide, a, .float32, s));
        try mlx.check(mlx.mlx_astype(&dt_wide, dt_bias, .float32, s));
        try mlx.check(mlx.mlx_add(&a_f32, a_wide, dt_wide, s));
    } else {
        try mlx.check(mlx.mlx_add(&a_plus_dt, a, dt_bias, s));
        try mlx.check(mlx.mlx_astype(&a_f32, a_plus_dt, .float32, s));
    }
    var exp_a = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(exp_a);
    try mlx.check(mlx.mlx_exp(&exp_a, a_f32, s));
    var sp_inner = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sp_inner);
    try mlx.check(mlx.mlx_log1p(&sp_inner, exp_a, s));

    var neg_decay = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(neg_decay);
    try mlx.check(mlx.mlx_multiply(&neg_decay, exp_A, sp_inner, s));
    var neg_neg = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(neg_neg);
    try mlx.check(mlx.mlx_negative(&neg_neg, neg_decay, s));
    var g_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g_f32);
    try mlx.check(mlx.mlx_exp(&g_f32, neg_neg, s));
    var g = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(g);
    try mlx.check(mlx.mlx_astype(&g, g_f32, gate_dtype, s));
    return g;
}

pub const GDN_PREWORK_SOURCE = arch_msl.qgdn.GDN_PREWORK_SOURCE;

var gdn_prework_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gdn_prework_engaged: bool = false;
pub var gdn_prework_override: ?bool = null; // test seam

fn gdnPreworkEnabled() bool {
    return gdn_prework_override orelse true;
}

pub var gdn_decode_fused_override: ?bool = null; // test seam

/// The decode-width GDN fusions (prework at S < 3, in-kernel gate/beta, the
/// norm-gate epilogue). Off = the pre-fusion decode path, op for op.
pub fn gdnDecodeFusedEnabled() bool {
    return gdn_decode_fused_override orelse true;
}

pub var gdn_decode_recur_override: ?bool = null; // test seam
pub var gdn_decode_recur_engaged: bool = false;
pub var gdn_verify_recur_engaged: bool = false;
pub var gdn_verify_fold_override: ?bool = null; // parity test seam
pub var gdn_verify_fold_engaged = false;
pub var gdn_verify_nocap_fold_engaged = false;

pub fn gdnVerifyFoldFor(seq_len: c_int) bool {
    // Capture verify runs stepFoldNocap (NT=512, no per-step state_seq writes) + Replay on rollback
    // at every verify width S=2..MAX_SEQ; keep stepFold reachable via `gdn_verify_fold_override` for parity tests.
    return seq_len >= 2 and seq_len <= gdn_decode.MAX_SEQ and (gdn_verify_fold_override orelse false);
}

/// Maximum speculative verify width for a Qwen4 config (`mtp.MAX_DEPTH + 1`).
pub const maxSpecVerifyRowsFor = qwen4_state.maxSpecVerifyRowsFor;

/// Exact number of recurrent states `spec_state_fixed` must hold per linear layer for speculative verify.
/// On standard Qwen4 geometry (kernel=4, dk=dv=128, hv%hk==0, !kda_vector_gate), solo and joined
/// verify run `gdn_decode.stepFoldNocap` + `Replay` (0 extra state slots) across `2..mtp.MAX_DEPTH + 1`,
/// or `gdn_decode.stepFold` (emitting `seq - 1` states) when `gdn_verify_fold_override` forces capture.
/// When wide verify rows exceed `gdn_decode.MAX_SEQ` (`maxSpecVerifyRowsFor > gdn_decode.MAX_SEQ`), wide verify runs
/// `gated_delta_step_seq` whose trimmed capture output (`proof/ssm-gdn/SsmRollback.lean`: `stock_trim`,
/// `trimmed_saving`) writes only rows `0..T-2` and needs `maxSpecVerifyRowsFor - 1` pre-allocated state
/// slots so `spec_state_seq` stores into `spec_state_fixed` with zero pool asks and zero `PlanEscape`.
pub fn specStateSlotsFor(cfg: *const @import("../model.zig").ModelConfig) u64 {
    const verify_max: c_int = @intCast(maxSpecVerifyRowsFor(cfg));
    const fused_ok = cfg.linear_conv_kernel_dim == 4 and !cfg.kda_vector_gate and
        cfg.linear_key_head_dim == 128 and cfg.linear_value_head_dim == 128 and
        cfg.linear_num_key_heads >= 1 and cfg.linear_num_value_heads % cfg.linear_num_key_heads == 0 and
        verify_max <= gdn_decode.MAX_SEQ and gdnDecodeRecurEnabled();
    if (!fused_ok) return @intCast(@max(verify_max - 1, 0));
    var slots: u64 = 0;
    var rows: c_int = 2;
    while (rows <= verify_max) : (rows += 1) {
        if (gdnVerifyFoldFor(rows)) slots = @max(slots, @as(u64, @intCast(rows - 1)));
    }
    return slots;
}

pub var gdn_check_env: ?bool = null;

/// `gdn_decode.step` + the norm-gate in place of prework -> recurrence -> norm-gate, so it
/// needs both of that chain's fusions.
pub fn gdnDecodeRecurEnabled() bool {
    return (gdn_decode_recur_override orelse true) and gdnDecodeFusedEnabled() and gdnPreworkEnabled();
}

fn getGdnPreworkKernel() !mlx.mlx_fast_metal_kernel {
    if (gdn_prework_kernel) |k| return k;
    const input_names = [_][*:0]const u8{ "qkv", "conv_state", "conv_w", "q_scale", "k_scale", "b_in", "a_in", "A_log", "dt_bias", "sigtab", "seq" };
    const output_names = [_][*:0]const u8{ "q_out", "k_out", "v_out", "conv_out", "g_out", "beta_out" };
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        "sushi_gdn_prework2",
        in_vec,
        out_vec,
        GDN_PREWORK_SOURCE,
        GDN_KERNEL_HEADER,
        true,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    gdn_prework_kernel = kernel;
    return kernel;
}

const GdnPreworkCfgKey = struct { hk: c_int, hv: c_int, seq: c_int, batch: c_int, c: c_int, qs: c_int, qo: c_int, bs: c_int, bo: c_int, as: c_int, ao: c_int, gate: mlx.mlx_dtype };
var gdn_prework_cfgs = QsaCfgCache(GdnPreworkCfgKey, 1){};

pub const GdnPrework = struct {
    q: mlx.mlx_array, // [B, S, Hk, 128] normed + scaled
    k: mlx.mlx_array, // [B, S, Hk, 128] normed + scaled
    v: mlx.mlx_array, // [B, S, Hv, 128] silu-activated
    conv_state: mlx.mlx_array, // [B, NKEEP, C] next conv state
    g: mlx.mlx_array, // [B, S, Hv] forget gate in `GdnPreworkArgs.gate_dtype`
    beta: mlx.mlx_array, // [B, S, Hv] sigmoid(b)
};
/// Rows (batch*seq) the promptRows / prework fusions serve. Batched S=1
/// decode admits B=1..64 separately (see `gdnNormGateFused` / `recurMaxBatch`,
/// mlx-serve #1673); this cap stays 16 for prompt rows.
pub const GDN_FUSED_MAX_ROWS: c_int = 16;

/// Batch ceiling for the fused decode recurrence + norm-gate: NAX Macs scale
/// to MAX_BATCH_ROWS (64), non-NAX keep the measured 16-row ceiling.
pub fn recurMaxBatch() c_int {
    return if (nax_gate.verifyQmmNaxAvailable()) @intCast(@import("../kv_cache.zig").MAX_BATCH_ROWS) else 16;
}

var gdn_prefill_fused_override: ?bool = null;
pub var gdn_prefill_engaged = false;
pub var gdn_state_f32_logged = false;

pub fn gdnPrefillFusedFor(seq: c_int, batch: c_int) bool {
    if (seq < 17 or batch < 1 or batch > 2 or seq > @divTrunc(@import("../hc_prefill.zig").max_seq, batch)) return false;
    return gdn_prefill_fused_override orelse true;
}

/// Inputs of the packed prework. `qkv`/`b`/`a` are read at `(off, stride)`
/// per row, so they may all alias one folded in_proj output.
pub const GdnPreworkArgs = struct {
    qkv: mlx.mlx_array, // rows of [.. QOFF + C ..] bf16
    qkv_off: c_int,
    qkv_stride: c_int,
    b: mlx.mlx_array, // rows of [.. BOFF + Hv ..] bf16
    b_off: c_int,
    b_stride: c_int,
    a: mlx.mlx_array,
    a_off: c_int,
    a_stride: c_int,
    A_log: mlx.mlx_array, // [Hv]
    dt_bias: mlx.mlx_array, // [Hv] bf16
    conv_state: mlx.mlx_array, // [B, NKEEP, C] bf16
    conv_w: mlx.mlx_array, // [C, 4, 1] bf16
    q_scale: mlx.mlx_array, // 0-dim bf16 (1/dk)
    k_scale: mlx.mlx_array, // 0-dim bf16 (1/sqrt(dk))
    hk: c_int,
    hv: c_int,
    dk: c_int,
    dv: c_int,
    seq: c_int,
    batch: c_int = 1,
    gate_dtype: mlx.mlx_dtype = .bfloat16, // `ModelConfig.gdnGateDtype()`
    /// Optional pre-allocated sole Cooler ring buffer `[>= batch*3*C, 1]` bf16 to receive `conv_state`
    /// directly via `kernelApplyInPlace`, avoiding a separate `copy_into` dispatch.
    direct_conv_out: ?mlx.mlx_array = null,
};

/// One fused dispatch for the GDN prework at S 1..16 x B batched slots
/// (batch*seq <= GDN_FUSED_MAX_ROWS; per-head gate archs only). Null →
/// caller keeps the composed chain. The caller owns all six outputs (and
/// installs `conv_state` into the SSM cache entry).
pub fn gdnPreworkFused(s: mlx.mlx_stream, in: GdnPreworkArgs) !?GdnPrework {
    if (!gdnPreworkEnabled()) return null;
    if (!gdnPrefillFusedFor(in.seq, in.batch) and (in.seq < 1 or in.batch < 1 or in.batch * in.seq > GDN_FUSED_MAX_ROWS)) return null;
    if (in.seq < 3 and !gdnDecodeFusedEnabled()) return null;
    if (in.dk != 128 or in.dv != 128 or (in.gate_dtype != .bfloat16 and in.gate_dtype != .float32)) return null;
    inline for (.{ in.qkv, in.b, in.a, in.conv_state, in.conv_w, in.dt_bias }) |arr| {
        if (mlx.mlx_array_dtype(arr) != .bfloat16) return null;
    }
    const wsh = mlx.getShape(in.conv_w);
    if (wsh.len < 2 or wsh[1] != 4) return null;
    const c_dim: c_int = in.hk * in.dk * 2 + in.hv * in.dv;
    const qsh = mlx.getShape(in.qkv);
    if (qsh.len != 3 or qsh[0] != in.batch or qsh[1] != in.seq or qsh[2] != in.qkv_stride or in.qkv_off + c_dim > in.qkv_stride) return null;
    const bsh = mlx.getShape(in.b);
    if (bsh.len != 3 or bsh[0] != in.batch or bsh[1] != in.seq or bsh[2] != in.b_stride or in.b_off + in.hv > in.b_stride) return null;
    const ash = mlx.getShape(in.a);
    if (ash.len != 3 or ash[0] != in.batch or ash[1] != in.seq or ash[2] != in.a_stride or in.a_off + in.hv > in.a_stride) return null;
    const csh = mlx.getShape(in.conv_state);
    if (csh.len != 3 or csh[0] != in.batch or csh[1] != 3 or csh[2] != c_dim) return null;

    const nkeep: c_int = 3;
    const key = GdnPreworkCfgKey{ .hk = in.hk, .hv = in.hv, .seq = in.seq, .batch = in.batch, .c = c_dim, .qs = in.qkv_stride, .qo = in.qkv_off, .bs = in.b_stride, .bo = in.b_off, .as = in.a_stride, .ao = in.a_off, .gate = in.gate_dtype };
    const gdn_prework_cfg = blk: {
        if (gdn_prework_cfgs.get(key)) |hit| break :blk hit[0];
        const config = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
        const q_shape = [_]c_int{ in.batch, in.seq, in.hk, in.dk };
        const v_shape = [_]c_int{ in.batch, in.seq, in.hv, in.dv };
        const st_shape = [_]c_int{ in.batch, nkeep, c_dim };
        const g_shape = [_]c_int{ in.batch, in.seq, in.hv };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &q_shape, 4, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &q_shape, 4, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &v_shape, 4, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &st_shape, 3, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &g_shape, 3, in.gate_dtype));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &g_shape, 3, .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, 32, in.batch * in.seq, 2 * in.hk + in.hv));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 32, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", .bfloat16));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "GT", in.gate_dtype));
        const ints = .{ .{ "HK", in.hk }, .{ "HV", in.hv }, .{ "DK", in.dk }, .{ "DV", in.dv }, .{ "NKEEP", nkeep }, .{ "C", c_dim }, .{ "TAB", @as(c_int, @intFromBool(in.seq >= 17)) }, .{ "QSTRIDE", in.qkv_stride }, .{ "QOFF", in.qkv_off }, .{ "BSTRIDE", in.b_stride }, .{ "BOFF", in.b_off }, .{ "ASTRIDE", in.a_stride }, .{ "AOFF", in.a_off } };
        inline for (ints) |kv| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, kv[0], kv[1]));
        gdn_prework_cfgs.put(key, .{config});
        break :blk config;
    };

    const kernel = try getGdnPreworkKernel();
    const seq_arr = try mlx.newInt(in.seq);
    defer _ = mlx.mlx_array_free(seq_arr);
    const inputs_arr = [_]mlx.mlx_array{ in.qkv, in.conv_state, in.conv_w, in.q_scale, in.k_scale, in.b, in.a, in.A_log, in.dt_bias, if (in.seq >= 17) try @import("../hc_prefill.zig").sigmoidTable(s) else in.qkv, seq_arr };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var out = GdnPrework{
        .q = .{ .ctx = null },
        .k = .{ .ctx = null },
        .v = .{ .ctx = null },
        .conv_state = .{ .ctx = null },
        .g = .{ .ctx = null },
        .beta = .{ .ctx = null },
    };
    errdefer {
        inline for (.{ &out.q, &out.k, &out.v, &out.conv_state, &out.g, &out.beta }) |p| {
            if (p.*.ctx != null) _ = mlx.mlx_array_free(p.*);
        }
    }
    var used_in_place = false;
    if (in.direct_conv_out) |conv_dst| {
        const q_shape = [_]c_int{ in.batch, in.seq, in.hk, in.dk };
        const v_shape = [_]c_int{ in.batch, in.seq, in.hv, in.dv };
        const st_shape = [_]c_int{ in.batch, nkeep, c_dim };
        const g_shape = [_]c_int{ in.batch, in.seq, in.hv };
        out.q = mlx.mlx_array_new();
        try mlx.check(mlx.engine.freshArray(&out.q, &q_shape, .bfloat16));
        out.k = mlx.mlx_array_new();
        try mlx.check(mlx.engine.freshArray(&out.k, &q_shape, .bfloat16));
        out.v = mlx.mlx_array_new();
        try mlx.check(mlx.engine.freshArray(&out.v, &v_shape, .bfloat16));
        out.g = mlx.mlx_array_new();
        try mlx.check(mlx.engine.freshArray(&out.g, &g_shape, in.gate_dtype));
        out.beta = mlx.mlx_array_new();
        try mlx.check(mlx.engine.freshArray(&out.beta, &g_shape, .bfloat16));
        const dsts = [_]mlx.mlx_array{ out.q, out.k, out.v, conv_dst, out.g, out.beta };
        if (mlx.kernelApplyInPlace(kernel, inputs_vec, gdn_prework_cfg, s, &dsts)) |rc| {
            try mlx.check(rc);
            out.conv_state = try gdn_decode.viewFixed(conv_dst, &st_shape, s);
            used_in_place = true;
        } else {
            inline for (.{ &out.q, &out.k, &out.v, &out.g, &out.beta }) |p| {
                if (p.*.ctx != null) _ = mlx.mlx_array_free(p.*);
                p.* = .{ .ctx = null };
            }
        }
    }
    if (!used_in_place) {
        var outputs_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(outputs_vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, gdn_prework_cfg, s));
        if (mlx.mlx_vector_array_size(outputs_vec) != 6) return error.MetalKernelBadOutputCount;
        out.q = mlx.mlx_array_new();
        out.k = mlx.mlx_array_new();
        out.v = mlx.mlx_array_new();
        out.conv_state = mlx.mlx_array_new();
        out.g = mlx.mlx_array_new();
        out.beta = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&out.q, outputs_vec, 0));
        try mlx.check(mlx.mlx_vector_array_get(&out.k, outputs_vec, 1));
        try mlx.check(mlx.mlx_vector_array_get(&out.v, outputs_vec, 2));
        try mlx.check(mlx.mlx_vector_array_get(&out.conv_state, outputs_vec, 3));
        try mlx.check(mlx.mlx_vector_array_get(&out.g, outputs_vec, 4));
        try mlx.check(mlx.mlx_vector_array_get(&out.beta, outputs_vec, 5));
    }
    if (!gdn_prework_engaged) {
        gdn_prework_engaged = true;
        log.info("[gdn] packed prework engaged: Hk={d} Hv={d} S={d} B={d}\n", .{ in.hk, in.hv, in.seq, in.batch });
    }
    return out;
}

// ── Fused GDN norm-gate epilogue ──
// rms_norm(y, norm_w) * silu(z) → flat [1, S, Hv*Dv] in ONE launch (the
// composed chain is rms_norm + sigmoid + multiply + multiply). Mirrors
// `rms_single_row`'s reduction (per-lane 4-element partials, simd_sum,
// precise rsqrt, `w * T(x * inv)`) and MLX's sigmoid, so it is bit-identical.
// z is read at (ZOFF, ZSTRIDE) so a wider projection row can hand it over.
pub const GDN_NORMGATE_HEADER = arch_msl.qgdn.GDN_NORMGATE_HEADER;
pub const GDN_NORMGATE_SOURCE = arch_msl.qgdn.GDN_NORMGATE_SOURCE;

var gdn_normgate_kernel: ?mlx.mlx_fast_metal_kernel = null;
var gdn_normgate_engaged: bool = false;
var gdn_normgate_declined: bool = false;
const GdnNormGateCfgKey = struct { hv: c_int, dv: c_int, seq: c_int, batch: c_int, zs: c_int, zo: c_int, swish: bool };
var gdn_normgate_cfgs = QsaCfgCache(GdnNormGateCfgKey, 1){};

fn getGdnNormGateKernel() !mlx.mlx_fast_metal_kernel {
    if (gdn_normgate_kernel) |k| return k;
    const input_names = [_][*:0]const u8{ "y", "z", "norm_w", "eps" };
    const output_names = [_][*:0]const u8{"out"};
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new("sushi_gdn_normgate", in_vec, out_vec, GDN_NORMGATE_SOURCE, GDN_NORMGATE_HEADER, true, false);
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    gdn_normgate_kernel = kernel;
    return kernel;
}

/// `rms_norm(y) * silu(z)` (or `* sigmoid(z)`) flattened to [B, S, Hv*Dv]. Null → composed chain.
/// 4 heads per threadgroup (4 simdgroups x 32 lanes), 1-pass vec<bfloat,4> register-cached y for DV=128
/// + clean scalar fallback for DV!=128, and register-local 0-ULP `sigmoid_bf16_exact` (no 128 KB LUT).
pub fn gdnNormGateFused(
    s: mlx.mlx_stream,
    y: mlx.mlx_array, // [B, S, Hv, Dv] bf16
    z: mlx.mlx_array, // rows of [.. ZOFF + Hv*Dv ..] bf16
    z_off: c_int,
    z_stride: c_int,
    norm_w: mlx.mlx_array, // [Dv] bf16
    eps: mlx.mlx_array, // 0-dim f32
    swish: bool, // true: silu(z) * y (qwen3.5); false: y * sigmoid(z) (qwen4_exp, KDA)
    hv: c_int,
    dv: c_int,
    batch: c_int,
    seq: c_int,
) !?mlx.mlx_array {
    if (dv <= 0 or hv <= 0 or batch <= 0 or seq <= 0 or z_off < 0) return null;
    const value_dim = std.math.mul(c_int, hv, dv) catch return null;
    const total_rows = std.math.mul(c_int, batch, seq) catch return null;
    const z_end = std.math.add(c_int, z_off, value_dim) catch return null;
    const prefill = gdnPrefillFusedFor(seq, batch);
    if (!prefill and !gdnDecodeFusedEnabled()) return null;
    const batch_decode = seq == 1 and batch >= 1 and batch <= recurMaxBatch();
    if (!prefill and !batch_decode and (seq < 1 or seq > GDN_FUSED_MAX_ROWS or batch < 1 or total_rows > GDN_FUSED_MAX_ROWS)) return null;
    if (eps.ctx == null or mlx.mlx_array_dtype(eps) != .float32) return null;
    inline for (.{ y, z, norm_w }, 0..) |arr, i| {
        if (arr.ctx == null) return null;
        if (mlx.mlx_array_dtype(arr) != .bfloat16) {
            if (!gdn_normgate_declined) {
                gdn_normgate_declined = true;
                log.info("[gdn] fused norm-gate declined: input {d} dtype {s}\n", .{ i, @tagName(mlx.mlx_array_dtype(arr)) });
            }
            return null;
        }
    }
    const ysh = mlx.getShape(y);
    const zsh = mlx.getShape(z);
    const wsh = mlx.getShape(norm_w);
    if (ysh.len != 4 or ysh[0] != batch or ysh[1] != seq or ysh[2] != hv or ysh[3] != dv or zsh.len != 3 or zsh[0] != batch or zsh[1] != seq or zsh[2] != z_stride or z_end > z_stride or wsh.len != 1 or wsh[0] != dv) {
        if (!gdn_normgate_declined) {
            gdn_normgate_declined = true;
            log.info("[gdn] fused norm-gate declined: y {any} z {any} w {any} z_off={d} z_stride={d} hv={d} dv={d} seq={d}\n", .{ ysh, zsh, wsh, z_off, z_stride, hv, dv, seq });
        }
        return null;
    }
    const key = GdnNormGateCfgKey{ .hv = hv, .dv = dv, .seq = seq, .batch = batch, .zs = z_stride, .zo = z_off, .swish = swish };
    const gdn_normgate_cfg = blk: {
        if (gdn_normgate_cfgs.get(key)) |hit| break :blk hit[0];
        const config = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
        const out_shape = [_]c_int{ batch, seq, value_dim };
        const head_groups: c_int = @divTrunc(hv + 3, 4);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &out_shape, 3, .bfloat16));
        // 4 heads per threadgroup (32 lanes x 4 simdgroups = 128 threads/TG), uniform per-SG `head >= HV` guard.
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, 32, head_groups * 4, total_rows));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 32, 4, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", .bfloat16));
        const ints = .{ .{ "HV", hv }, .{ "DV", dv }, .{ "ZSTRIDE", z_stride }, .{ "ZOFF", z_off } };
        inline for (ints) |kv| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, kv[0], kv[1]));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "SWISH", @intFromBool(swish)));
        gdn_normgate_cfgs.put(key, .{config});
        break :blk config;
    };
    const kernel = try getGdnNormGateKernel();
    const inputs_arr = [_]mlx.mlx_array{ y, z, norm_w, eps };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, gdn_normgate_cfg, s));
    if (mlx.mlx_vector_array_size(outputs_vec) != 1) return error.MetalKernelBadOutputCount;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_vector_array_get(&out, outputs_vec, 0));
    if (!gdn_normgate_engaged) {
        gdn_normgate_engaged = true;
        log.info("[gdn] fused norm-gate engaged: Hv={d} Dv={d} S={d} gate={s}\n", .{ hv, dv, seq, if (swish) "swish" else "sigmoid" });
    }
    return out;
}

/// Fused GDN norm-gate -> symmetric `int8` (`GS in {32, 64, 128}`, `WITH_QSUM in {0, 1}`).
/// Mirrors `GDN_NORMGATE_SOURCE`'s exact per-head RMSNorm and register-local `sigmoid_bf16_exact`,
/// then quantizes directly into `QuantizedActivation` `(xq, xs)` with zero-padded `rpad` tail rows.
pub const GDN_NORMGATE_INT8_SOURCE = arch_msl.qgdn.GDN_NORMGATE_INT8_SOURCE;

pub var gdn_normgate_int8_calls: u64 = 0;
pub var gdn_input_prequant_calls: u64 = 0;

var gdn_normgate_int8_kernel: ?mlx.mlx_fast_metal_kernel = null;
const GdnNormGateInt8CfgKey = struct { hv: c_int, seq: c_int, batch: c_int, zs: c_int, zo: c_int, swish: bool, plan: PreQuantPlan };
var gdn_normgate_int8_cfgs = QsaCfgCache(GdnNormGateInt8CfgKey, 1){};

fn getGdnNormGateInt8Kernel() !mlx.mlx_fast_metal_kernel {
    if (gdn_normgate_int8_kernel) |k| return k;
    const input_names = [_][*:0]const u8{ "y", "z", "norm_w", "eps" };
    const output_names = [_][*:0]const u8{ "xq", "xs" };
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new("sushi_gdn_normgate_int8", in_vec, out_vec, GDN_NORMGATE_INT8_SOURCE, GDN_NORMGATE_HEADER, true, false);
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    gdn_normgate_int8_kernel = kernel;
    return kernel;
}

/// Fused `rms_norm(y) * gate(z)` -> `PreQuantActivation` `(xq, xs)` for `la.out`, avoiding the
/// `[B, S, Hv*128]` BF16 buffer and standalone `quantizeRows` dispatch. Returns null when ineligible.
pub fn gdnNormGatePreQuant(
    s: mlx.mlx_stream,
    y: mlx.mlx_array, // [B, S, Hv, Dv] bf16
    z: mlx.mlx_array, // [B, S, ZSTRIDE] bf16
    z_off: c_int,
    z_stride: c_int,
    norm_w: mlx.mlx_array, // [Dv] bf16
    eps: mlx.mlx_array, // 0-dim f32
    swish: bool,
    hv: c_int,
    dv: c_int,
    batch: c_int,
    seq: c_int,
    plan: PreQuantPlan,
) !?PreQuantActivation {
    if (plan == .none or !mlx.streamIsGpu(s) or !nax_gate.verifyQmmNaxAvailable()) return null;
    if (dv != 128 or hv <= 0 or batch <= 0 or seq <= 0 or z_off < 0) return null;
    inline for (.{ y, z, norm_w }) |arr| {
        if (arr.ctx == null or mlx.mlx_array_dtype(arr) != .bfloat16) return null;
    }
    if (eps.ctx == null or mlx.mlx_array_dtype(eps) != .float32) return null;
    const ysh = mlx.getShape(y);
    const zsh = mlx.getShape(z);
    const wsh = mlx.getShape(norm_w);
    const k = std.math.mul(c_int, hv, dv) catch return null;
    if (ysh.len != 4 or ysh[0] != batch or ysh[1] != seq or ysh[2] != hv or ysh[3] != dv) return null;
    if (zsh.len != 3 or zsh[0] != batch or zsh[1] != seq or zsh[2] != z_stride or z_off + k > z_stride) return null;
    if (wsh.len != 1 or wsh[0] != dv) return null;

    const total_rows = std.math.mul(c_int, batch, seq) catch return null;
    const rpad: c_int = std.math.cast(c_int, @divTrunc(@as(i64, total_rows) + 63, 64) * 64) orelse return null;
    const gs: u32 = switch (plan) {
        .none => return null,
        .affine_g64 => 64,
        .affine_g128, .fp8_block_g128 => 128,
        .mxfp8_g32 => 32,
    };
    const with_qsum = plan == .affine_g64 or plan == .affine_g128;
    const kg: c_int = @divExact(k, @as(c_int, @intCast(gs)));

    const key = GdnNormGateInt8CfgKey{ .hv = hv, .seq = seq, .batch = batch, .zs = z_stride, .zo = z_off, .swish = swish, .plan = plan };
    const cfg = blk: {
        if (gdn_normgate_int8_cfgs.get(key)) |hit| break :blk hit[0];
        const c = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(c);
        if (with_qsum) {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ rpad, k }, 2, .int8));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ rpad, 2 * kg }, 2, .float32));
        } else {
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ 1, rpad, k }, 3, .int8));
            try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(c, &[_]c_int{ 1, rpad, kg }, 3, .float32));
        }
        const head_groups: c_int = @divTrunc(hv + 3, 4);
        // 4 heads per threadgroup (32 lanes x 4 simdgroups = 128 threads/TG), uniform per-SG `head >= HV` guard.
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(c, 32, head_groups * 4, rpad));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(c, 32, 4, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(c, "T", .bfloat16));
        const ints = .{
            .{ "HV", hv },
            .{ "DV", dv },
            .{ "ZSTRIDE", z_stride },
            .{ "ZOFF", z_off },
            .{ "SWISH", @as(c_int, @intFromBool(swish)) },
            .{ "GS", @as(c_int, @intCast(gs)) },
            .{ "WITH_QSUM", @as(c_int, @intFromBool(with_qsum)) },
        };
        inline for (ints) |kv| try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(c, kv[0], kv[1]));
        gdn_normgate_int8_cfgs.put(key, .{c});
        break :blk c;
    };

    const kernel = try getGdnNormGateInt8Kernel();
    const inputs_arr = [_]mlx.mlx_array{ y, z, norm_w, eps };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, cfg, s));
    if (mlx.mlx_vector_array_size(outputs_vec) != 2) return error.MetalKernelBadOutputCount;
    var xq = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(xq);
    var xs = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(xs);
    try mlx.check(mlx.mlx_vector_array_get(&xq, outputs_vec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&xs, outputs_vec, 1));
    gdn_normgate_int8_calls +%= 1;
    return if (with_qsum)
        .{ .affine = .{ .xq = xq, .xs = xs, .rows = total_rows, .k = k, .rpad = rpad, .dtype = .bfloat16, .group_size = gs } }
    else
        .{ .fp8 = .{ .xq = xq, .xs = xs, .batch = 1, .rows = total_rows, .k = k, .rpad = rpad, .dtype = .bfloat16, .group_size = gs } };
}

/// Shared `PreQuantPlan` covering every input linear of a GDN layer (`qkv`, `z`, and `ab` or `a`+`b`),
/// or `.none` when any projection requires a BF16 input.
pub fn gdnInputPreQuantPlan(self: *const Trunk, la: *const LinearAttnWeights, batch: c_int, seq_len: c_int, dt: mlx.mlx_dtype) PreQuantPlan {
    return gdnInputPreQuantPlanWithLora(self, la, batch, seq_len, dt, null);
}

pub fn gdnInputPreQuantPlanWithLora(self: *const Trunk, la: *const LinearAttnWeights, batch: c_int, seq_len: c_int, dt: mlx.mlx_dtype, lora: ?*const qwen4_common.LayerLoraGpu) PreQuantPlan {
    if (trunk_mod.shared().linear_tap != null or batch <= 0 or seq_len <= 0) return .none;
    if (lora) |l| if (l.hasGdnIn()) return .none;
    const rows: usize = @as(usize, @intCast(batch)) * @as(usize, @intCast(seq_len));
    const hidden: c_int = @intCast(self.config.hidden_size);
    const lctx = self.linearCtx();
    if (la.ab != .absent) {
        return Linear.sharedPreQuantPlan(lctx, &.{ &la.qkv, &la.z, &la.ab }, rows, hidden, dt);
    }
    return Linear.sharedPreQuantPlan(lctx, &.{ &la.qkv, &la.z, &la.a, &la.b }, rows, hidden, dt);
}

/// GatedDeltaNet consuming a pre-quantized INT8 activation (`hc_prefill.mix -> int8`), projecting
/// `qkv`, `z`, and `ab`/`a`+`b` directly via `Linear.applySharedPreQuant` and releasing `*qa`
/// immediately before conv1d and recurrence.
pub fn gatedDeltaNetPreQuant(
    self: *Trunk,
    qa: *?PreQuantActivation,
    la: *const LinearAttnWeights,
    ssm: *SSMCacheEntry,
    layer_idx: usize,
    batch: c_int,
    seq_len: c_int,
    is_prefill: bool,
) !mlx.mlx_array {
    return gatedDeltaNetPreQuantWithLora(self, qa, la, ssm, layer_idx, batch, seq_len, is_prefill, null);
}

pub fn gatedDeltaNetPreQuantWithLora(
    self: *Trunk,
    qa: *?PreQuantActivation,
    la: *const LinearAttnWeights,
    ssm: *SSMCacheEntry,
    layer_idx: usize,
    batch: c_int,
    seq_len: c_int,
    is_prefill: bool,
    lora: ?*const qwen4_common.LayerLoraGpu,
) !mlx.mlx_array {
    const qa_val = qa.* orelse return error.PreQuantApplyFailed;
    const x_shape = [_]c_int{ batch, seq_len, @intCast(self.config.hidden_size) };
    const lctx = self.linearCtx();
    var projected: GdnVerifyInputs = .{};
    errdefer {
        if (projected.qkv.ctx != null) _ = mlx.mlx_array_free(projected.qkv);
        if (projected.z.ctx != null) _ = mlx.mlx_array_free(projected.z);
        if (projected.a.ctx != null) _ = mlx.mlx_array_free(projected.a);
        if (projected.b.ctx != null) _ = mlx.mlx_array_free(projected.b);
    }
    if (la.ab != .absent) {
        var outs3: [3]mlx.mlx_array = .{ .{}, .{}, .{} };
        if (!(try Linear.applySharedPreQuant(lctx, qa_val, &x_shape, &.{ &la.qkv, &la.z, &la.ab }, &outs3))) {
            return error.PreQuantApplyFailed;
        }
        projected.qkv = outs3[0];
        projected.z = outs3[1];
        projected.a = outs3[2];
        projected.b = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&projected.b, projected.a));
    } else {
        var outs4: [4]mlx.mlx_array = .{ .{}, .{}, .{}, .{} };
        if (!(try Linear.applySharedPreQuant(lctx, qa_val, &x_shape, &.{ &la.qkv, &la.z, &la.a, &la.b }, &outs4))) {
            return error.PreQuantApplyFailed;
        }
        projected.qkv = outs4[0];
        projected.z = outs4[1];
        projected.a = outs4[2];
        projected.b = outs4[3];
    }
    qa_val.deinit();
    qa.* = null;
    gdn_input_prequant_calls +%= 1;
    // Ownership of `projected` slices transfers into `gatedDeltaNetProjectedWithLora`.
    const vals = projected;
    projected = .{};
    return gatedDeltaNetProjectedWithLora(self, .{}, la, ssm, layer_idx, batch, seq_len, is_prefill, vals, false, lora);
}

/// `arr[:, :, start..stop]` as a lazy view.
fn sliceLastDim(arr: mlx.mlx_array, start: c_int, stop: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const sh = mlx.getShape(arr);
    if (sh.len != 3) return error.BadShape;
    const st = [_]c_int{ 0, 0, start };
    const en = [_]c_int{ sh[0], sh[1], stop };
    const strides = [_]c_int{ 1, 1, 1 };
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice(&out, arr, &st, 3, &en, 3, &strides, 3, s));
    return out;
}

fn gdnTestRun(comptime seq: bool, comptime vec: bool, q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, g: mlx.mlx_array, beta: mlx.mlx_array, state_in: mlx.mlx_array, B: c_int, T: c_int, Hk: c_int, Hv: c_int, Dk: c_int, Dv: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const T_scalar = try mlx.newInt(T);
    defer _ = mlx.mlx_array_free(T_scalar);
    const y_shape = [_]c_int{ B, T, Hv, Dv };
    const config = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(config);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &y_shape, 4, .bfloat16));
    if (seq) {
        std.debug.assert(T >= 2);
        const ss_shape = [_]c_int{ T - 1, B, Hv, Dv, Dk };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &ss_shape, 5, .bfloat16));
        // Final state is its own output (written from registers); capture-tail
        // trim sizes `state_seq` to `T - 1` rows (`t + 1 < T`).
        const so_shape = [_]c_int{ B, Hv, Dv, Dk };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &so_shape, 4, .bfloat16));
    } else {
        const so_shape = [_]c_int{ B, Hv, Dv, Dk };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &so_shape, 4, .bfloat16));
    }
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, 32, Dv, B * Hv));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 32, 4, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "InT", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "StT", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "OutT", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "Dk", Dk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "Dv", Dv));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "Hk", Hk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "Hv", Hv));

    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    if (seq) {
        const seq_stride = try mlx.newInt(B * Hv * Dv * Dk);
        defer _ = mlx.mlx_array_free(seq_stride);
        const inputs_arr = [_]mlx.mlx_array{ q, k, v, g, beta, state_in, T_scalar, seq_stride };
        const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
        defer _ = mlx.mlx_vector_array_free(inputs_vec);
        const kern = try getGdnKernelSeq(vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kern, inputs_vec, config, s));
        // Final state comes from the dedicated state_out output — after the
        // capture-tail trim, state_seq[T-1] is never written.
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_vector_array_get(&out, outputs_vec, 2));
        return out;
    } else {
        const inputs_arr = [_]mlx.mlx_array{ q, k, v, g, beta, state_in, T_scalar };
        const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
        defer _ = mlx.mlx_vector_array_free(inputs_vec);
        const kern = try getGdnKernel(vec);
        try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kern, inputs_vec, config, s));
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_vector_array_get(&out, outputs_vec, 1));
        return out;
    }
}

fn gdnTestRunSerial(comptime vec: bool, q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, g: mlx.mlx_array, beta: mlx.mlx_array, initial: mlx.mlx_array, B: c_int, T: c_int, Hk: c_int, Hv: c_int, Dk: c_int, Dv: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    var state = try standinRef(initial);
    errdefer _ = mlx.mlx_array_free(state);
    const sources = [_]mlx.mlx_array{ q, k, v, g, beta };
    for (0..@intCast(T)) |t| {
        var rows: [5]mlx.mlx_array = @splat(.{});
        defer for (rows) |row| {
            if (row.ctx != null) _ = mlx.mlx_array_free(row);
        };
        for (sources, 0..) |src, i| {
            const shape = mlx.getShape(src);
            var starts: [4]c_int = @splat(0);
            var stops: [4]c_int = @splat(1);
            const steps: [4]c_int = @splat(1);
            @memcpy(stops[0..shape.len], shape);
            starts[1] = @intCast(t);
            stops[1] = @intCast(t + 1);
            rows[i] = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&rows[i], src, &starts, shape.len, &stops, shape.len, &steps, shape.len, s));
        }
        const next = try gdnTestRun(false, vec, rows[0], rows[1], rows[2], rows[3], rows[4], state, B, 1, Hk, Hv, Dk, Dv, s);
        _ = mlx.mlx_array_free(state);
        state = next;
    }
    return state;
}

fn gdnTestRunSeqAt(q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, g: mlx.mlx_array, beta: mlx.mlx_array, state_in: mlx.mlx_array, B: c_int, T: c_int, Hk: c_int, Hv: c_int, Dk: c_int, Dv: c_int, pos: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const T_scalar = try mlx.newInt(T);
    defer _ = mlx.mlx_array_free(T_scalar);
    const y_shape = [_]c_int{ B, T, Hv, Dv };
    const config = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(config);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &y_shape, 4, .bfloat16));
    std.debug.assert(T >= 2);
    const ss_shape = [_]c_int{ T - 1, B, Hv, Dv, Dk };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &ss_shape, 5, .bfloat16));
    const so_shape = [_]c_int{ B, Hv, Dv, Dk };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &so_shape, 4, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, 32, Dv, B * Hv));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 32, 4, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "InT", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "StT", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "OutT", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "Dk", Dk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "Dv", Dv));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "Hk", Hk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "Hv", Hv));
    const seq_stride = try mlx.newInt(B * Hv * Dv * Dk);
    defer _ = mlx.mlx_array_free(seq_stride);
    const inputs_arr = [_]mlx.mlx_array{ q, k, v, g, beta, state_in, T_scalar, seq_stride };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    const kern = try getGdnKernelSeq(false);
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kern, inputs_vec, config, s));
    var ss = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ss);
    try mlx.check(mlx.mlx_vector_array_get(&ss, outputs_vec, 1));
    const start = [_]c_int{ pos, 0, 0, 0, 0 };
    const stop = [_]c_int{ pos + 1, B, Hv, Dv, Dk };
    const strides = [_]c_int{ 1, 1, 1, 1, 1 };
    var sliced = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sliced);
    try mlx.check(mlx.mlx_slice(&sliced, ss, &start, 5, &stop, 5, &strides, 5, s));
    const fshape = [_]c_int{ B, Hv, Dv, Dk };
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_reshape(&out, sliced, &fshape, 4, s));
    return out;
}

const GdnHostRef = struct { y: []f32, state: []f32 };

/// f64 host ground truth of the exact GDN recurrence (the stock kernel's
/// math, per house rule: GPU parity is judged vs fp32+ ground truth, never
/// kernel-vs-kernel bf16 agreement).
fn gdnHostRef(
    al: std.mem.Allocator,
    qd: []const f32,
    kd: []const f32,
    vd: []const f32,
    gd: []const f32,
    bd: []const f32,
    sd: []const f32,
    B: usize,
    T: usize,
    Hk: usize,
    Hv: usize,
    Dk: usize,
    Dv: usize,
) !GdnHostRef {
    const y = try al.alloc(f32, B * T * Hv * Dv);
    errdefer al.free(y);
    const st_out = try al.alloc(f32, B * Hv * Dv * Dk);
    errdefer al.free(st_out);
    const S = try al.alloc(f64, Dv * Dk);
    defer al.free(S);
    const group = Hv / Hk;
    for (0..B) |b| {
        for (0..Hv) |hv| {
            const hk = hv / group;
            for (0..Dv) |dvi| {
                for (0..Dk) |dki| S[dvi * Dk + dki] = sd[((b * Hv + hv) * Dv + dvi) * Dk + dki];
            }
            for (0..T) |t| {
                const gt: f64 = gd[(b * T + t) * Hv + hv];
                const bt: f64 = bd[(b * T + t) * Hv + hv];
                const kbase = ((b * T + t) * Hk + hk) * Dk;
                for (S) |*x| x.* *= gt;
                for (0..Dv) |dvi| {
                    var kv: f64 = 0;
                    for (0..Dk) |dki| kv += S[dvi * Dk + dki] * @as(f64, kd[kbase + dki]);
                    const delta = (@as(f64, vd[((b * T + t) * Hv + hv) * Dv + dvi]) - kv) * bt;
                    var out: f64 = 0;
                    for (0..Dk) |dki| {
                        S[dvi * Dk + dki] += @as(f64, kd[kbase + dki]) * delta;
                        out += S[dvi * Dk + dki] * @as(f64, qd[kbase + dki]);
                    }
                    y[((b * T + t) * Hv + hv) * Dv + dvi] = @floatCast(out);
                }
            }
            for (0..Dv) |dvi| {
                for (0..Dk) |dki| st_out[((b * Hv + hv) * Dv + dvi) * Dk + dki] = @floatCast(S[dvi * Dk + dki]);
            }
        }
    }
    return .{ .y = y, .state = st_out };
}

const GdnRunOut = struct { y: mlx.mlx_array, state: mlx.mlx_array };

/// Run the GDN recurrence via the stock single-state kernel (blocked=false)
/// or the blocked-seq prefill kernel (blocked=true) and return BOTH outputs.
fn gdnRunYState(route: GdnRoute, tb_requested: u32, q: mlx.mlx_array, k: mlx.mlx_array, v: mlx.mlx_array, g: mlx.mlx_array, beta: mlx.mlx_array, state_in: mlx.mlx_array, B: c_int, T: c_int, Hk: c_int, Hv: c_int, Dk: c_int, Dv: c_int, s: mlx.mlx_stream) !GdnRunOut {
    // Mirror the production route exactly: dtypes read off the arrays, block
    // size clamped to what the staging budget allows at that width.
    const in_dtype = mlx.mlx_array_dtype(q);
    const st_dtype = mlx.mlx_array_dtype(state_in);
    const tb = gdnBlockTFor(tb_requested, Dk, mlx.mlx_array_itemsize(q)) orelse return error.GdnBlockedDeclined;
    const T_scalar = try mlx.newInt(T);
    defer _ = mlx.mlx_array_free(T_scalar);
    const y_shape = [_]c_int{ B, T, Hv, Dv };
    const so_shape = [_]c_int{ B, Hv, Dv, Dk };
    const config = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(config);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &y_shape, 4, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &so_shape, 4, st_dtype));
    try gdnSetGrid(config, route, Dv, Hv, B);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "InT", in_dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "StT", st_dtype));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "OutT", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "Dk", Dk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "Dv", Dv));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "Hk", Hk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "Hv", Hv));

    const inputs_arr = [_]mlx.mlx_array{ q, k, v, g, beta, state_in, T_scalar };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    const kern = try gdnRouteKernel(route, tb, false);
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kern, inputs_vec, config, s));
    if (mlx.mlx_vector_array_size(outputs_vec) != 2) return error.MetalKernelBadOutputCount;
    var yo = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(yo);
    var so = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(so);
    try mlx.check(mlx.mlx_vector_array_get(&yo, outputs_vec, 0));
    try mlx.check(mlx.mlx_vector_array_get(&so, outputs_vec, 1));
    return .{ .y = yo, .state = so };
}

fn maxAbsDiff(a: []const f32, b: []const f32) f32 {
    var m: f32 = 0;
    for (a, b) |x, y| m = @max(m, @abs(x - y));
    return m;
}

/// `in_dtype` is the ACTIVATION width q/k/v arrive in. bf16 is the common
/// case; an f16 checkpoint promotes its activations to f32 (f16 ⊕ f32 scalar),
/// which is a different kernel specialization AND a different threadgroup
/// budget — both covered by the sweep below.
const GdnCase = struct { B: c_int, T: c_int, Hk: c_int, Hv: c_int, Dv: c_int, tb: u32, in_dtype: mlx.mlx_dtype = .bfloat16, state_dtype: mlx.mlx_dtype = .bfloat16 };

/// GPU bit-exact equality + finiteness flag for test parity assertions (equivalent to `qkvExpectBitsEqual`, batchable).
fn gdnBitEqualFlag(s: mlx.mlx_stream, a: mlx.mlx_array, b: mlx.mlx_array) !mlx.mlx_array {
    const sa = mlx.getShape(a);
    const sb = mlx.getShape(b);
    try testing.expectEqualSlices(c_int, sa, sb);
    const dt = mlx.mlx_array_dtype(a);
    try testing.expectEqual(dt, mlx.mlx_array_dtype(b));
    const view_dt: mlx.mlx_dtype = switch (dt) {
        .float32 => .uint32,
        .bfloat16, .float16 => .uint16,
        else => return error.UnsupportedDtype,
    };
    var ac = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ac);
    var bc = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bc);
    try mlx.check(mlx.mlx_contiguous(&ac, a, false, s));
    try mlx.check(mlx.mlx_contiguous(&bc, b, false, s));
    var av = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(av);
    var bv = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bv);
    try mlx.check(mlx.mlx_view(&av, ac, view_dt, s));
    try mlx.check(mlx.mlx_view(&bv, bc, view_dt, s));
    var eq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eq);
    try mlx.check(mlx.mlx_array_equal(&eq, av, bv, false, s));
    var fa = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(fa);
    var fb = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(fb);
    try mlx.check(mlx.mlx_isfinite(&fa, ac, s));
    try mlx.check(mlx.mlx_isfinite(&fb, bc, s));
    var fin_ab = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(fin_ab);
    try mlx.check(mlx.mlx_logical_and(&fin_ab, fa, fb, s));
    var all_fin = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(all_fin);
    try mlx.check(mlx.mlx_all(&all_fin, fin_ab, false, s));
    var ok = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(ok);
    try mlx.check(mlx.mlx_logical_and(&ok, eq, all_fin, s));
    return ok;
}

/// Exact numerical equality (rejecting NaN) as a lazy scalar bool for batched test evaluation.
fn gdnEqFlag(s: mlx.mlx_stream, a: mlx.mlx_array, b: mlx.mlx_array) !mlx.mlx_array {
    var eq = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(eq);
    try mlx.check(mlx.mlx_equal(&eq, a, b, s));
    var all = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(all);
    try mlx.check(mlx.mlx_all(&all, eq, false, s));
    return all;
}

/// Lazy f32 max-abs-diff scalar for batched test evaluation.
fn gdnMaxDiffScalar(s: mlx.mlx_stream, a: mlx.mlx_array, b: mlx.mlx_array) !mlx.mlx_array {
    var a32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a32);
    var b32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b32);
    try mlx.check(mlx.mlx_astype(&a32, a, .float32, s));
    try mlx.check(mlx.mlx_astype(&b32, b, .float32, s));
    var diff = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(diff);
    try mlx.check(mlx.mlx_subtract(&diff, a32, b32, s));
    var adiff = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(adiff);
    try mlx.check(mlx.mlx_abs(&adiff, diff, s));
    var mx = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(mx);
    try mlx.check(mlx.mlx_max(&mx, adiff, false, s));
    return mx;
}

fn gdnEvalFlags(flags: []const mlx.mlx_array) !void {
    if (flags.len == 0) return;
    const vec = mlx.mlx_vector_array_new_data(flags.ptr, flags.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    try mlx.check(mlx.mlx_eval(vec));
    for (flags) |f| {
        var ok = false;
        try mlx.check(mlx.mlx_array_item_bool(&ok, f));
        try testing.expect(ok);
    }
}

/// Runs one geometry through host ref + stock + blocked and asserts the
/// blocked kernel is no less accurate than the stock kernel it replaces.
fn gdnBlockedParityCase(case: GdnCase, s: mlx.mlx_stream) !void {
    const al = testing.allocator;
    const B = case.B;
    const T = case.T;
    const Hk = case.Hk;
    const Hv = case.Hv;
    const Dk: c_int = 128;
    const Dv = case.Dv;
    const qn: usize = @intCast(B * T * Hk * Dk);
    const vn: usize = @intCast(B * T * Hv * Dv);
    const gn: usize = @intCast(B * T * Hv);
    const sn: usize = @intCast(B * Hv * Dv * Dk);

    var prng = std.Random.DefaultPrng.init(0xB10C5ED);
    const rnd = prng.random();
    const qd = try al.alloc(f32, qn);
    defer al.free(qd);
    const kd = try al.alloc(f32, qn);
    defer al.free(kd);
    const vd = try al.alloc(f32, vn);
    defer al.free(vd);
    const gd = try al.alloc(f32, gn);
    defer al.free(gd);
    const bd = try al.alloc(f32, gn);
    defer al.free(bd);
    const sd = try al.alloc(f32, sn);
    defer al.free(sd);
    for (qd) |*x| x.* = bf16Trunc(rnd.float(f32) - 0.5);
    for (kd) |*x| x.* = bf16Trunc(rnd.float(f32) - 0.5);
    for (vd) |*x| x.* = bf16Trunc(rnd.float(f32) - 0.5);
    for (gd) |*x| x.* = bf16Trunc(0.5 + 0.4 * rnd.float(f32));
    for (bd) |*x| x.* = bf16Trunc(rnd.float(f32));
    for (sd) |*x| x.* = bf16Trunc(rnd.float(f32) - 0.5);

    const ref = try gdnHostRef(al, qd, kd, vd, gd, bd, sd, @intCast(B), @intCast(T), @intCast(Hk), @intCast(Hv), @intCast(Dk), @intCast(Dv));
    defer al.free(ref.y);
    defer al.free(ref.state);

    const qsh = [_]c_int{ B, T, Hk, Dk };
    const vsh = [_]c_int{ B, T, Hv, Dv };
    const gsh = [_]c_int{ B, T, Hv };
    const ssh = [_]c_int{ B, Hv, Dv, Dk };
    const q32 = try mlx.newData(qd.ptr, &qsh, .float32);
    defer _ = mlx.mlx_array_free(q32);
    const k32 = try mlx.newData(kd.ptr, &qsh, .float32);
    defer _ = mlx.mlx_array_free(k32);
    const v32 = try mlx.newData(vd.ptr, &vsh, .float32);
    defer _ = mlx.mlx_array_free(v32);
    const g32 = try mlx.newData(gd.ptr, &gsh, .float32);
    defer _ = mlx.mlx_array_free(g32);
    const b32 = try mlx.newData(bd.ptr, &gsh, .float32);
    defer _ = mlx.mlx_array_free(b32);
    const st32 = try mlx.newData(sd.ptr, &ssh, .float32);
    defer _ = mlx.mlx_array_free(st32);

    var q = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q);
    var kk = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kk);
    var v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v);
    var g = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g);
    var beta = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(beta);
    var st = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(st);
    // Mirrors the live dtype signature: q/k/v/beta follow the ACTIVATION width
    // (bf16 checkpoints stay bf16; f16 checkpoints promote to f32), `g` is
    // always bf16 because it comes out of our fused gate kernel, and the SSM
    // state buffer is always bf16 because we allocate it that way. The mixed
    // set is the point — the kernel must read each input at its own width.
    try mlx.check(mlx.mlx_astype(&q, q32, case.in_dtype, s));
    try mlx.check(mlx.mlx_astype(&kk, k32, case.in_dtype, s));
    try mlx.check(mlx.mlx_astype(&v, v32, case.in_dtype, s));
    try mlx.check(mlx.mlx_astype(&g, g32, .bfloat16, s));
    try mlx.check(mlx.mlx_astype(&beta, b32, case.in_dtype, s));
    try mlx.check(mlx.mlx_astype(&st, st32, case.state_dtype, s));

    const routes = [_]GdnRoute{ .stock, .blocked, .pipelined };
    var outs: [routes.len]GdnRunOut = undefined;
    var made_outs: usize = 0;
    defer for (outs[0..made_outs]) |o| {
        _ = mlx.mlx_array_free(o.y);
        _ = mlx.mlx_array_free(o.state);
    };
    var f32_arrs: [routes.len * 2]mlx.mlx_array = @splat(.{ .ctx = null });
    defer for (f32_arrs) |arr| {
        if (arr.ctx != null) _ = mlx.mlx_array_free(arr);
    };
    for (routes, 0..) |route, ri| {
        outs[ri] = try gdnRunYState(route, if (route == .stock) 16 else case.tb, q, kk, v, g, beta, st, B, T, Hk, Hv, Dk, Dv, s);
        made_outs += 1;
        if (ri > 0) try testing.expectEqual(case.state_dtype, mlx.mlx_array_dtype(outs[ri].state));
        inline for (.{ outs[ri].y, outs[ri].state }, 0..) |src, oi| {
            var c_arr = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(c_arr);
            try mlx.check(mlx.mlx_contiguous(&c_arr, src, false, s));
            var dst = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(dst);
            try mlx.check(mlx.mlx_astype(&dst, c_arr, .float32, s));
            f32_arrs[ri * 2 + oi] = dst;
        }
    }
    {
        const vec = mlx.mlx_vector_array_new_data(&f32_arrs, f32_arrs.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_eval(vec));
    }
    const stock_y = (mlx.mlx_array_data_float32(f32_arrs[0]) orelse return error.InvalidDtype)[0..vn];
    const stock_st = (mlx.mlx_array_data_float32(f32_arrs[1]) orelse return error.InvalidDtype)[0..sn];
    // No-worse-than-reference: the blocked kernel's error vs the f64 ground
    // truth must not exceed the stock kernel's (both bf16-out; 1.5x headroom
    // covers fp32 summation-order differences, gross bugs blow way past it).
    for (stock_y) |x| try testing.expect(std.math.isFinite(x));
    for (stock_st) |x| try testing.expect(std.math.isFinite(x));
    for (ref.y) |x| try testing.expect(std.math.isFinite(x));
    for (ref.state) |x| try testing.expect(std.math.isFinite(x));
    const stock_y_err = maxAbsDiff(stock_y, ref.y);
    const stock_st_err = maxAbsDiff(stock_st, ref.state);
    for (routes[1..], 1..) |route, ri| {
        const got_y = (mlx.mlx_array_data_float32(f32_arrs[ri * 2]) orelse return error.InvalidDtype)[0..vn];
        const got_st = (mlx.mlx_array_data_float32(f32_arrs[ri * 2 + 1]) orelse return error.InvalidDtype)[0..sn];
        for (got_y) |x| try testing.expect(std.math.isFinite(x));
        for (got_st) |x| try testing.expect(std.math.isFinite(x));
        const y_err = maxAbsDiff(got_y, ref.y);
        const st_err = maxAbsDiff(got_st, ref.state);
        if (y_err > 1.5 * stock_y_err + 0.02 or st_err > 1.5 * stock_st_err + 0.02) {
            std.debug.print(
                "GDN {s} parity FAIL (B={d} T={d} Hk={d} Hv={d} Dv={d} tb={d}): y {d:.5} vs stock {d:.5}, state {d:.5} vs stock {d:.5}\n",
                .{ @tagName(route), case.B, case.T, case.Hk, case.Hv, case.Dv, case.tb, y_err, stock_y_err, st_err, stock_st_err },
            );
            return error.GdnBlockedParityFailed;
        }
    }
}

fn gdnChunkContinuity(route: GdnRoute, split: c_int, state_dtype: mlx.mlx_dtype) !void {
    const s = mlx.gpuStream();
    const al = testing.allocator;
    const B: c_int = 1;
    const T: c_int = 100;
    const T1: c_int = split; // non-multiple of TB=32: exercises the ragged tail mid-sequence
    const Hk: c_int = 2;
    const Hv: c_int = 4;
    const Dk: c_int = 128;
    const Dv: c_int = 64;
    const qn: usize = @intCast(B * T * Hk * Dk);
    const vn: usize = @intCast(B * T * Hv * Dv);
    const gn: usize = @intCast(B * T * Hv);
    const sn: usize = @intCast(B * Hv * Dv * Dk);

    var prng = std.Random.DefaultPrng.init(0x5EC0DD);
    const rnd = prng.random();
    const qd = try al.alloc(f32, qn);
    defer al.free(qd);
    const kd = try al.alloc(f32, qn);
    defer al.free(kd);
    const vd = try al.alloc(f32, vn);
    defer al.free(vd);
    const gd = try al.alloc(f32, gn);
    defer al.free(gd);
    const bd = try al.alloc(f32, gn);
    defer al.free(bd);
    const sd = try al.alloc(f32, sn);
    defer al.free(sd);
    for (qd) |*x| x.* = bf16Trunc(rnd.float(f32) - 0.5);
    for (kd) |*x| x.* = bf16Trunc(rnd.float(f32) - 0.5);
    for (vd) |*x| x.* = bf16Trunc(rnd.float(f32) - 0.5);
    for (gd) |*x| x.* = bf16Trunc(0.5 + 0.4 * rnd.float(f32));
    for (bd) |*x| x.* = bf16Trunc(rnd.float(f32));
    for (sd) |*x| x.* = bf16Trunc(rnd.float(f32) - 0.5);

    const qsh = [_]c_int{ B, T, Hk, Dk };
    const vsh = [_]c_int{ B, T, Hv, Dv };
    const gsh = [_]c_int{ B, T, Hv };
    const ssh = [_]c_int{ B, Hv, Dv, Dk };
    const q32 = try mlx.newData(qd.ptr, &qsh, .float32);
    defer _ = mlx.mlx_array_free(q32);
    const k32 = try mlx.newData(kd.ptr, &qsh, .float32);
    defer _ = mlx.mlx_array_free(k32);
    const v32 = try mlx.newData(vd.ptr, &vsh, .float32);
    defer _ = mlx.mlx_array_free(v32);
    const g32 = try mlx.newData(gd.ptr, &gsh, .float32);
    defer _ = mlx.mlx_array_free(g32);
    const b32 = try mlx.newData(bd.ptr, &gsh, .float32);
    defer _ = mlx.mlx_array_free(b32);
    const st32 = try mlx.newData(sd.ptr, &ssh, .float32);
    defer _ = mlx.mlx_array_free(st32);

    var q = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q);
    var kk = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kk);
    var v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v);
    var g = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g);
    var beta = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(beta);
    var st = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(st);
    try mlx.check(mlx.mlx_astype(&q, q32, .bfloat16, s));
    try mlx.check(mlx.mlx_astype(&kk, k32, .bfloat16, s));
    try mlx.check(mlx.mlx_astype(&v, v32, .bfloat16, s));
    try mlx.check(mlx.mlx_astype(&g, g32, .bfloat16, s));
    try mlx.check(mlx.mlx_astype(&beta, b32, .bfloat16, s));
    try mlx.check(mlx.mlx_astype(&st, st32, state_dtype, s));

    // Full run.
    const full = try gdnRunYState(route, 32, q, kk, v, g, beta, st, B, T, Hk, Hv, Dk, Dv, s);
    defer _ = mlx.mlx_array_free(full.y);
    defer _ = mlx.mlx_array_free(full.state);

    // Split run: [0, T1) then [T1, T), carrying the bf16 state — exactly what
    // chunked prefill does (ssm_state hand-off between forwardWith chunks).
    const strides4 = [_]c_int{ 1, 1, 1, 1 };
    const strides3 = [_]c_int{ 1, 1, 1 };
    var q1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q1);
    var k1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k1);
    var v1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v1);
    var g1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g1);
    var b1 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b1);
    try mlx.check(mlx.mlx_slice(&q1, q, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ B, T1, Hk, Dk }, 4, &strides4, 4, s));
    try mlx.check(mlx.mlx_slice(&k1, kk, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ B, T1, Hk, Dk }, 4, &strides4, 4, s));
    try mlx.check(mlx.mlx_slice(&v1, v, &[_]c_int{ 0, 0, 0, 0 }, 4, &[_]c_int{ B, T1, Hv, Dv }, 4, &strides4, 4, s));
    try mlx.check(mlx.mlx_slice(&g1, g, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ B, T1, Hv }, 3, &strides3, 3, s));
    try mlx.check(mlx.mlx_slice(&b1, beta, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ B, T1, Hv }, 3, &strides3, 3, s));
    var q2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q2);
    var k2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k2);
    var v2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v2);
    var g2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g2);
    var b2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b2);
    try mlx.check(mlx.mlx_slice(&q2, q, &[_]c_int{ 0, T1, 0, 0 }, 4, &[_]c_int{ B, T, Hk, Dk }, 4, &strides4, 4, s));
    try mlx.check(mlx.mlx_slice(&k2, kk, &[_]c_int{ 0, T1, 0, 0 }, 4, &[_]c_int{ B, T, Hk, Dk }, 4, &strides4, 4, s));
    try mlx.check(mlx.mlx_slice(&v2, v, &[_]c_int{ 0, T1, 0, 0 }, 4, &[_]c_int{ B, T, Hv, Dv }, 4, &strides4, 4, s));
    try mlx.check(mlx.mlx_slice(&g2, g, &[_]c_int{ 0, T1, 0 }, 3, &[_]c_int{ B, T, Hv }, 3, &strides3, 3, s));
    try mlx.check(mlx.mlx_slice(&b2, beta, &[_]c_int{ 0, T1, 0 }, 3, &[_]c_int{ B, T, Hv }, 3, &strides3, 3, s));

    const part1 = try gdnRunYState(route, 32, q1, k1, v1, g1, b1, st, B, T1, Hk, Hv, Dk, Dv, s);
    defer _ = mlx.mlx_array_free(part1.y);
    defer _ = mlx.mlx_array_free(part1.state);
    const part2 = try gdnRunYState(route, 32, q2, k2, v2, g2, b2, part1.state, B, T - T1, Hk, Hv, Dk, Dv, s);
    defer _ = mlx.mlx_array_free(part2.y);
    defer _ = mlx.mlx_array_free(part2.state);

    const full_st = try evalToF32(al, full.state, sn, s);
    defer al.free(full_st);
    const split_st = try evalToF32(al, part2.state, sn, s);
    defer al.free(split_st);

    // The only divergence allowed is the one bf16 state rounding injected at
    // the boundary (live chunked prefill injects the identical rounding).
    for (full_st) |x| try testing.expect(std.math.isFinite(x));
    for (split_st) |x| try testing.expect(std.math.isFinite(x));
    var max_mag: f32 = 0;
    for (full_st) |x| max_mag = @max(max_mag, @abs(x));
    const tol = 0.02 * max_mag + 0.02;
    const st_diff = maxAbsDiff(full_st, split_st);
    try testing.expect(st_diff < tol);

    // y of the second chunk must also line up with the full run's tail.
    var y_tail = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(y_tail);
    try mlx.check(mlx.mlx_slice(&y_tail, full.y, &[_]c_int{ 0, T1, 0, 0 }, 4, &[_]c_int{ B, T, Hv, Dv }, 4, &strides4, 4, s));
    const n2: usize = @intCast(B * (T - T1) * Hv * Dv);
    const tail_f = try evalToF32(al, y_tail, n2, s);
    defer al.free(tail_f);
    const part2_y = try evalToF32(al, part2.y, n2, s);
    defer al.free(part2_y);
    for (tail_f) |x| try testing.expect(std.math.isFinite(x));
    for (part2_y) |x| try testing.expect(std.math.isFinite(x));
    try testing.expect(maxAbsDiff(tail_f, part2_y) < tol);
}

/// A gate probe: exact at bf16, a few ulps of g at f32 (precise::exp against MLX's exp).
fn gdnGateExpectClose(got: mlx.mlx_array, want: mlx.mlx_array, gate_dt: mlx.mlx_dtype, s: mlx.mlx_stream) !void {
    try testing.expectEqual(gate_dt, mlx.mlx_array_dtype(got));
    try testing.expectEqual(gate_dt, mlx.mlx_array_dtype(want));
    const d = try attn256MaxDiff(got, want, s);
    if (gate_dt == .bfloat16) try testing.expectEqual(@as(f32, 0.0), d) else try testing.expect(d <= 1e-6);
}

fn gdnPreworkCase(gate_dt: mlx.mlx_dtype) !void {
    const s = mlx.gpuStream();
    gdn_prefill_fused_override = true;
    defer gdn_prefill_fused_override = null;
    gdn_prework_override = true;
    defer gdn_prework_override = null;
    gdn_decode_fused_override = true;
    defer gdn_decode_fused_override = null;
    var cache = try KVCache.init(testing.allocator, 0);
    defer cache.deinit();
    var xfm = std.mem.zeroInit(Trunk, .{ .s = s, .allocator = testing.allocator, .cache = cache });
    var prng = std.Random.DefaultPrng.init(0x6D1);
    const rnd = prng.random();

    const hk: c_int = 2;
    const hv: c_int = 4;
    const dk: c_int = 128;
    const dv: c_int = 128;
    const c_dim: c_int = hk * dk * 2 + hv * dv;
    const key_dim: c_int = hk * dk;
    const value_dim: c_int = hv * dv;

    const q_scale = try bf16Scalar(1.0 / 128.0, s);
    defer _ = mlx.mlx_array_free(q_scale);
    const k_scale = try bf16Scalar(@sqrt(1.0 / 128.0), s);
    defer _ = mlx.mlx_array_free(k_scale);
    var ones_w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ones_w);
    const ones_shape = [_]c_int{dk};
    try mlx.check(mlx.mlx_ones(&ones_w, &ones_shape, 1, .bfloat16, s));
    const hv_shape = [_]c_int{hv};
    const A_log = try attn256RandBf16(rnd, &hv_shape, s);
    defer _ = mlx.mlx_array_free(A_log);
    const dt_bias = try attn256RandBf16(rnd, &hv_shape, s);
    defer _ = mlx.mlx_array_free(dt_bias);

    const max_seq: c_int = 8703;
    const qkv_full = try test_support.testRandUniformBf16(rnd, &.{ 1, max_seq, c_dim }, -0.5, 0.5, s);
    defer _ = mlx.mlx_array_free(qkv_full);
    const z_full = try test_support.testRandUniformBf16(rnd, &.{ 1, max_seq, value_dim }, -0.5, 0.5, s);
    defer _ = mlx.mlx_array_free(z_full);
    // Wide-range b/a so the gate's exp/log1p branches are all exercised.
    const b_full = try test_support.testRandUniformBf16(rnd, &.{ 1, max_seq, hv }, -8.0, 8.0, s);
    defer _ = mlx.mlx_array_free(b_full);
    const a_full = try test_support.testRandUniformBf16(rnd, &.{ 1, max_seq, hv }, -8.0, 8.0, s);
    defer _ = mlx.mlx_array_free(a_full);
    const st_shape = [_]c_int{ 1, 3, c_dim };
    const conv_state_rand = try test_support.testRandUniformBf16(rnd, &st_shape, -0.5, 0.5, s);
    defer _ = mlx.mlx_array_free(conv_state_rand);
    var conv_state_zero = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(conv_state_zero);
    try mlx.check(mlx.mlx_zeros(&conv_state_zero, &st_shape, 3, .bfloat16, s));
    const w_shape = [_]c_int{ c_dim, 4, 1 };
    const conv_w = try test_support.testRandUniformBf16(rnd, &w_shape, -0.5, 0.5, s);
    defer _ = mlx.mlx_array_free(conv_w);

    for ([_]c_int{ 1, 2, 3, 5, 9, 10, 16, 17, 65, 513, 8703 }) |seq| {
        const qkv_shape = [_]c_int{ 1, seq, c_dim };
        const qkv = try gdnRecurRows(qkv_full, 0, seq, s);
        defer _ = mlx.mlx_array_free(qkv);
        const conv_state = if (seq == 17) conv_state_zero else conv_state_rand;
        const ba_shape = [_]c_int{ 1, seq, hv };
        const b_in = try gdnRecurRows(b_full, 0, seq, s);
        defer _ = mlx.mlx_array_free(b_in);
        const a_in = try gdnRecurRows(a_full, 0, seq, s);
        defer _ = mlx.mlx_array_free(a_in);

        const pre = (try gdnPreworkFused(s, .{
            .qkv = qkv,
            .qkv_off = 0,
            .qkv_stride = c_dim,
            .b = b_in,
            .b_off = 0,
            .b_stride = hv,
            .a = a_in,
            .a_off = 0,
            .a_stride = hv,
            .A_log = A_log,
            .dt_bias = dt_bias,
            .conv_state = conv_state,
            .conv_w = conv_w,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .hk = hk,
            .hv = hv,
            .dk = dk,
            .dv = dv,
            .seq = seq,
            .gate_dtype = gate_dt,
        })) orelse return error.FusedDeclined;
        defer _ = mlx.mlx_array_free(pre.q);
        defer _ = mlx.mlx_array_free(pre.k);
        defer _ = mlx.mlx_array_free(pre.v);
        defer _ = mlx.mlx_array_free(pre.conv_state);
        defer _ = mlx.mlx_array_free(pre.g);
        defer _ = mlx.mlx_array_free(pre.beta);

        var eq_flags: [32]mlx.mlx_array = @splat(.{ .ctx = null });
        var n_eq: usize = 0;
        defer for (eq_flags[0..n_eq]) |f| {
            _ = mlx.mlx_array_free(f);
        };
        var gate_diffs: [2]mlx.mlx_array = @splat(.{ .ctx = null });
        var n_gd: usize = 0;
        defer for (gate_diffs[0..n_gd]) |f| {
            _ = mlx.mlx_array_free(f);
        };

        // Composed reference — the production chain, op for op.
        var conv_input = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(conv_input);
        {
            const arr = [_]mlx.mlx_array{ conv_state, qkv };
            const vec = mlx.mlx_vector_array_new_data(&arr, 2);
            defer _ = mlx.mlx_vector_array_free(vec);
            try mlx.check(mlx.mlx_concatenate_axis(&conv_input, vec, 1, s));
        }
        var ref_state = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_state);
        {
            const start = [_]c_int{ 0, seq, 0 };
            const stop = [_]c_int{ 1, seq + 3, c_dim };
            const strides = [_]c_int{ 1, 1, 1 };
            try mlx.check(mlx.mlx_slice(&ref_state, conv_input, &start, 3, &stop, 3, &strides, 3, s));
        }
        var conv_raw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(conv_raw);
        try mlx.check(mlx.mlx_conv1d(&conv_raw, conv_input, conv_w, 1, 0, 1, c_dim, s));
        var sig = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sig);
        try mlx.check(mlx.mlx_sigmoid(&sig, conv_raw, s));
        var conv_out = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(conv_out);
        try mlx.check(mlx.mlx_multiply(&conv_out, conv_raw, sig, s));

        const strides3 = [_]c_int{ 1, 1, 1 };
        {
            var v_flat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(v_flat);
            const start = [_]c_int{ 0, 0, key_dim * 2 };
            const stop = [_]c_int{ 1, seq, key_dim * 2 + value_dim };
            try mlx.check(mlx.mlx_slice(&v_flat, conv_out, &start, 3, &stop, 3, &strides3, 3, s));
            var v_heads = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(v_heads);
            const v_shape = [_]c_int{ 1, seq, hv, dv };
            try mlx.check(mlx.mlx_reshape(&v_heads, v_flat, &v_shape, 4, s));
            eq_flags[n_eq] = try gdnEqFlag(s, pre.v, v_heads);
            n_eq += 1;
        }
        inline for (.{
            .{ @as(c_int, 0), key_dim, hk, dk, q_scale, pre.q },
            .{ key_dim, key_dim * 2, hk, dk, k_scale, pre.k },
        }) |case| {
            var flat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(flat);
            const start = [_]c_int{ 0, 0, case[0] };
            const stop = [_]c_int{ 1, seq, case[1] };
            try mlx.check(mlx.mlx_slice(&flat, conv_out, &start, 3, &stop, 3, &strides3, 3, s));
            var heads = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(heads);
            const h_shape = [_]c_int{ 1, seq, case[2], case[3] };
            try mlx.check(mlx.mlx_reshape(&heads, flat, &h_shape, 4, s));
            var nrm = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(nrm);
            try mlx.check(mlx.mlx_fast_rms_norm(&nrm, heads, ones_w, 1e-6, s));
            var scaled = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(scaled);
            try mlx.check(mlx.mlx_multiply(&scaled, nrm, case[4], s));
            eq_flags[n_eq] = try gdnEqFlag(s, case[5], scaled);
            n_eq += 1;
        }
        eq_flags[n_eq] = try gdnEqFlag(s, pre.conv_state, ref_state);
        n_eq += 1;

        // Gate + beta against the graph chain.
        const g_ref = try gdnGateChain(A_log, a_in, dt_bias, gate_dt, s);
        defer _ = mlx.mlx_array_free(g_ref);
        try testing.expectEqual(gate_dt, mlx.mlx_array_dtype(pre.g));
        try testing.expectEqual(gate_dt, mlx.mlx_array_dtype(g_ref));
        if (gate_dt == .bfloat16) {
            eq_flags[n_eq] = try gdnEqFlag(s, pre.g, g_ref);
            n_eq += 1;
        } else {
            gate_diffs[n_gd] = try gdnMaxDiffScalar(s, pre.g, g_ref);
            n_gd += 1;
        }
        if (gate_dt == xfm.config.gdnGateDtype()) {
            const g_compiled = try computeGdnGate(&xfm, A_log, a_in, dt_bias);
            defer _ = mlx.mlx_array_free(g_compiled);
            try testing.expectEqual(gate_dt, mlx.mlx_array_dtype(g_compiled));
            if (gate_dt == .bfloat16) {
                eq_flags[n_eq] = try gdnEqFlag(s, pre.g, g_compiled);
                n_eq += 1;
            } else {
                gate_diffs[n_gd] = try gdnMaxDiffScalar(s, pre.g, g_compiled);
                n_gd += 1;
            }
        }
        var beta_ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(beta_ref);
        try mlx.check(mlx.mlx_sigmoid(&beta_ref, b_in, s));
        eq_flags[n_eq] = try gdnEqFlag(s, pre.beta, beta_ref);
        n_eq += 1;

        // Folded layout: [qkv | z | b | a] rows read through offsets must
        // reproduce the unfolded call exactly.
        var raw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(raw);
        {
            const z = try gdnRecurRows(z_full, 0, seq, s);
            defer _ = mlx.mlx_array_free(z);
            const arr = [_]mlx.mlx_array{ qkv, z, b_in, a_in };
            const vec = mlx.mlx_vector_array_new_data(&arr, 4);
            defer _ = mlx.mlx_vector_array_free(vec);
            try mlx.check(mlx.mlx_concatenate_axis(&raw, vec, 2, s));
        }
        const width = c_dim + value_dim + 2 * hv;
        const pre2 = (try gdnPreworkFused(s, .{
            .qkv = raw,
            .qkv_off = 0,
            .qkv_stride = width,
            .b = raw,
            .b_off = c_dim + value_dim,
            .b_stride = width,
            .a = raw,
            .a_off = c_dim + value_dim + hv,
            .a_stride = width,
            .A_log = A_log,
            .dt_bias = dt_bias,
            .conv_state = conv_state,
            .conv_w = conv_w,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .hk = hk,
            .hv = hv,
            .dk = dk,
            .dv = dv,
            .seq = seq,
            .gate_dtype = gate_dt,
        })) orelse return error.FusedDeclined;
        defer _ = mlx.mlx_array_free(pre2.q);
        defer _ = mlx.mlx_array_free(pre2.k);
        defer _ = mlx.mlx_array_free(pre2.v);
        defer _ = mlx.mlx_array_free(pre2.conv_state);
        defer _ = mlx.mlx_array_free(pre2.g);
        defer _ = mlx.mlx_array_free(pre2.beta);
        inline for (.{ .{ pre.q, pre2.q }, .{ pre.k, pre2.k }, .{ pre.v, pre2.v }, .{ pre.conv_state, pre2.conv_state }, .{ pre.g, pre2.g }, .{ pre.beta, pre2.beta } }) |pair| {
            eq_flags[n_eq] = try gdnEqFlag(s, pair[0], pair[1]);
            n_eq += 1;
        }

        // Batched arm (B=2 merged slots): row 0 of the batched outputs is
        // bit-identical to the single-batch outputs above; row 1 to a
        // second slot's own single-batch run.
        if (seq <= 8 or seq == 65) {
            const qkv_b = try test_support.testRandUniformBf16(rnd, &qkv_shape, -0.5, 0.5, s);
            defer _ = mlx.mlx_array_free(qkv_b);
            const st_b = try test_support.testRandUniformBf16(rnd, &st_shape, -0.5, 0.5, s);
            defer _ = mlx.mlx_array_free(st_b);
            const b_b = try test_support.testRandUniformBf16(rnd, &ba_shape, -8.0, 8.0, s);
            defer _ = mlx.mlx_array_free(b_b);
            const a_b = try test_support.testRandUniformBf16(rnd, &ba_shape, -8.0, 8.0, s);
            defer _ = mlx.mlx_array_free(a_b);
            const cat0 = struct {
                fn f(st: mlx.mlx_stream, x0: mlx.mlx_array, x1: mlx.mlx_array) !mlx.mlx_array {
                    const arr = [_]mlx.mlx_array{ x0, x1 };
                    const vec = mlx.mlx_vector_array_new_data(&arr, 2);
                    defer _ = mlx.mlx_vector_array_free(vec);
                    var out = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(out);
                    try mlx.check(mlx.mlx_concatenate_axis(&out, vec, 0, st));
                    return out;
                }
            }.f;
            const row0 = struct {
                fn f(st: mlx.mlx_stream, x: mlx.mlx_array, i: c_int) !mlx.mlx_array {
                    const sh = mlx.getShape(x);
                    var start: [4]c_int = .{ i, 0, 0, 0 };
                    var stop: [4]c_int = .{ i + 1, 0, 0, 0 };
                    const strides: [4]c_int = .{ 1, 1, 1, 1 };
                    for (1..sh.len) |d| stop[d] = sh[d];
                    _ = &start;
                    var out = mlx.mlx_array_new();
                    errdefer _ = mlx.mlx_array_free(out);
                    try mlx.check(mlx.mlx_slice(&out, x, &start, @intCast(sh.len), &stop, @intCast(sh.len), &strides, @intCast(sh.len), st));
                    return out;
                }
            }.f;
            const qkv2 = try cat0(s, qkv, qkv_b);
            defer _ = mlx.mlx_array_free(qkv2);
            const st2 = try cat0(s, conv_state, st_b);
            defer _ = mlx.mlx_array_free(st2);
            const b2 = try cat0(s, b_in, b_b);
            defer _ = mlx.mlx_array_free(b2);
            const a2 = try cat0(s, a_in, a_b);
            defer _ = mlx.mlx_array_free(a2);
            var args_b = GdnPreworkArgs{ .qkv = qkv2, .qkv_off = 0, .qkv_stride = c_dim, .b = b2, .b_off = 0, .b_stride = hv, .a = a2, .a_off = 0, .a_stride = hv, .A_log = A_log, .dt_bias = dt_bias, .conv_state = st2, .conv_w = conv_w, .q_scale = q_scale, .k_scale = k_scale, .hk = hk, .hv = hv, .dk = dk, .dv = dv, .seq = seq, .batch = 2, .gate_dtype = gate_dt };
            const preb = (try gdnPreworkFused(s, args_b)) orelse return error.FusedDeclined;
            defer inline for (.{ preb.q, preb.k, preb.v, preb.conv_state, preb.g, preb.beta }) |arr| {
                _ = mlx.mlx_array_free(arr);
            };
            args_b.qkv = qkv_b;
            args_b.conv_state = st_b;
            args_b.b = b_b;
            args_b.a = a_b;
            args_b.batch = 1;
            const pre_b1 = (try gdnPreworkFused(s, args_b)) orelse return error.FusedDeclined;
            defer inline for (.{ pre_b1.q, pre_b1.k, pre_b1.v, pre_b1.conv_state, pre_b1.g, pre_b1.beta }) |arr| {
                _ = mlx.mlx_array_free(arr);
            };
            inline for (.{ .{ preb.q, pre.q, pre_b1.q }, .{ preb.k, pre.k, pre_b1.k }, .{ preb.v, pre.v, pre_b1.v }, .{ preb.conv_state, pre.conv_state, pre_b1.conv_state }, .{ preb.g, pre.g, pre_b1.g }, .{ preb.beta, pre.beta, pre_b1.beta } }) |tri| {
                const r0 = try row0(s, tri[0], 0);
                defer _ = mlx.mlx_array_free(r0);
                const r1 = try row0(s, tri[0], 1);
                defer _ = mlx.mlx_array_free(r1);
                eq_flags[n_eq] = try gdnEqFlag(s, r0, tri[1]);
                n_eq += 1;
                eq_flags[n_eq] = try gdnEqFlag(s, r1, tri[2]);
                n_eq += 1;
            }
        }
        const ev = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(ev);
        for (eq_flags[0..n_eq]) |f| _ = mlx.mlx_vector_array_append_value(ev, f);
        for (gate_diffs[0..n_gd]) |f| _ = mlx.mlx_vector_array_append_value(ev, f);
        try mlx.check(mlx.mlx_eval(ev));
        for (eq_flags[0..n_eq]) |f| {
            var ok = false;
            try mlx.check(mlx.mlx_array_item_bool(&ok, f));
            try testing.expect(ok);
        }
        for (gate_diffs[0..n_gd]) |f| {
            var d: f32 = 0;
            try mlx.check(mlx.mlx_array_item_float32(&d, f));
            try testing.expect(d <= 1e-6);
        }
    }

    // Unsupported widths/head dimensions and disabled decode/prefill arms decline.
    {
        const qkv_shape = [_]c_int{ 1, 2, c_dim };
        const qkv = try attn256RandBf16(rnd, &qkv_shape, s);
        defer _ = mlx.mlx_array_free(qkv);
        const conv_state = conv_state_rand;
        const ba_shape = [_]c_int{ 1, 2, hv };
        const ba = try attn256RandBf16(rnd, &ba_shape, s);
        defer _ = mlx.mlx_array_free(ba);
        var args = GdnPreworkArgs{
            .qkv = qkv,
            .qkv_off = 0,
            .qkv_stride = c_dim,
            .b = ba,
            .b_off = 0,
            .b_stride = hv,
            .a = ba,
            .a_off = 0,
            .a_stride = hv,
            .A_log = A_log,
            .dt_bias = dt_bias,
            .conv_state = conv_state,
            .conv_w = conv_w,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .hk = hk,
            .hv = hv,
            .dk = dk,
            .dv = dv,
            .seq = 2,
            .gate_dtype = gate_dt,
        };
        args.seq = 17;
        gdn_prefill_fused_override = false;
        try std.testing.expect((try gdnPreworkFused(s, args)) == null);
        gdn_prefill_fused_override = true;
        args.seq = @import("../hc_prefill.zig").max_seq + 1;
        try std.testing.expect((try gdnPreworkFused(s, args)) == null);
        args.seq = 17;
        args.batch = 3;
        try std.testing.expect((try gdnPreworkFused(s, args)) == null);
        args.batch = 2;
        args.seq = 9;
        try std.testing.expect((try gdnPreworkFused(s, args)) == null);
        args.batch = 1;
        args.seq = 2;
        args.dk = 64;
        try std.testing.expect((try gdnPreworkFused(s, args)) == null);
        args.dk = 128;
        gdn_decode_fused_override = false;
        try std.testing.expect((try gdnPreworkFused(s, args)) == null);
        gdn_decode_fused_override = true;
    }
}

fn gdnPreworkBatchedCase(gate_dt: mlx.mlx_dtype) !void {
    const s = mlx.gpuStream();
    gdn_prework_override = true;
    defer gdn_prework_override = null;
    gdn_decode_fused_override = true;
    defer gdn_decode_fused_override = null;
    var prng = std.Random.DefaultPrng.init(0xB16);
    const rnd = prng.random();
    const hk: c_int = 16;
    const hv: c_int = 48;
    const dk: c_int = 128;
    const dv: c_int = 128;
    const c_dim: c_int = hk * dk * 2 + hv * dv;
    const seq: c_int = 1;
    const q_scale = try bf16Scalar(1.0 / 128.0, s);
    defer _ = mlx.mlx_array_free(q_scale);
    const k_scale = try bf16Scalar(@sqrt(1.0 / 128.0), s);
    defer _ = mlx.mlx_array_free(k_scale);
    var ones_w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ones_w);
    const ones_shape = [_]c_int{dk};
    try mlx.check(mlx.mlx_ones(&ones_w, &ones_shape, 1, .bfloat16, s));
    const key_dim: c_int = hk * dk;
    const value_dim: c_int = hv * dv;
    const hv_shape = [_]c_int{hv};
    const A_log = try attn256RandBf16(rnd, &hv_shape, s);
    defer _ = mlx.mlx_array_free(A_log);
    const dt_bias = try attn256RandBf16(rnd, &hv_shape, s);
    defer _ = mlx.mlx_array_free(dt_bias);
    const w_shape = [_]c_int{ c_dim, 4, 1 };
    const conv_w = try attn256RandBf16(rnd, &w_shape, s);
    defer _ = mlx.mlx_array_free(conv_w);

    const row0 = struct {
        fn f(st: mlx.mlx_stream, x: mlx.mlx_array, i: c_int) !mlx.mlx_array {
            const sh = mlx.getShape(x);
            var start: [4]c_int = .{ i, 0, 0, 0 };
            var stop: [4]c_int = .{ i + 1, 0, 0, 0 };
            const strides: [4]c_int = .{ 1, 1, 1, 1 };
            for (1..sh.len) |d| stop[d] = sh[d];
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_slice(&out, x, &start, @intCast(sh.len), &stop, @intCast(sh.len), &strides, @intCast(sh.len), st));
            return out;
        }
    }.f;

    for ([_]c_int{ 6, 8, 16 }) |batch| {
        const qkv_shape = [_]c_int{ batch, seq, c_dim };
        const qkv = try attn256RandBf16(rnd, &qkv_shape, s);
        defer _ = mlx.mlx_array_free(qkv);
        const st_shape = [_]c_int{ batch, 3, c_dim };
        const conv_state = try attn256RandBf16(rnd, &st_shape, s);
        defer _ = mlx.mlx_array_free(conv_state);
        const ba_shape = [_]c_int{ batch, seq, hv };
        const b_in = try attn256RandBf16Scaled(rnd, &ba_shape, 16.0, s);
        defer _ = mlx.mlx_array_free(b_in);
        const a_in = try attn256RandBf16Scaled(rnd, &ba_shape, 16.0, s);
        defer _ = mlx.mlx_array_free(a_in);
        const preb = (try gdnPreworkFused(s, .{
            .qkv = qkv,
            .qkv_off = 0,
            .qkv_stride = c_dim,
            .b = b_in,
            .b_off = 0,
            .b_stride = hv,
            .a = a_in,
            .a_off = 0,
            .a_stride = hv,
            .A_log = A_log,
            .dt_bias = dt_bias,
            .conv_state = conv_state,
            .conv_w = conv_w,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .hk = hk,
            .hv = hv,
            .dk = dk,
            .dv = dv,
            .seq = seq,
            .batch = batch,
            .gate_dtype = gate_dt,
        })) orelse return error.FusedDeclined;
        defer inline for (.{ preb.q, preb.k, preb.v, preb.conv_state, preb.g, preb.beta }) |arr| {
            _ = mlx.mlx_array_free(arr);
        };
        var conv_input = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(conv_input);
        {
            const arr = [_]mlx.mlx_array{ conv_state, qkv };
            const vec = mlx.mlx_vector_array_new_data(&arr, 2);
            defer _ = mlx.mlx_vector_array_free(vec);
            try mlx.check(mlx.mlx_concatenate_axis(&conv_input, vec, 1, s));
        }
        var ref_state = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_state);
        {
            const start = [_]c_int{ 0, seq, 0 };
            const stop = [_]c_int{ batch, seq + 3, c_dim };
            const strides = [_]c_int{ 1, 1, 1 };
            try mlx.check(mlx.mlx_slice(&ref_state, conv_input, &start, 3, &stop, 3, &strides, 3, s));
        }
        var conv_raw = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(conv_raw);
        try mlx.check(mlx.mlx_conv1d(&conv_raw, conv_input, conv_w, 1, 0, 1, c_dim, s));
        var sig = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sig);
        try mlx.check(mlx.mlx_sigmoid(&sig, conv_raw, s));
        var conv_out = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(conv_out);
        try mlx.check(mlx.mlx_multiply(&conv_out, conv_raw, sig, s));
        const strides3 = [_]c_int{ 1, 1, 1 };
        {
            var v_flat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(v_flat);
            const start = [_]c_int{ 0, 0, key_dim * 2 };
            const stop = [_]c_int{ batch, seq, key_dim * 2 + value_dim };
            try mlx.check(mlx.mlx_slice(&v_flat, conv_out, &start, 3, &stop, 3, &strides3, 3, s));
            var v_heads = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(v_heads);
            const v_shape = [_]c_int{ batch, seq, hv, dv };
            try mlx.check(mlx.mlx_reshape(&v_heads, v_flat, &v_shape, 4, s));
            const d_v = try attn256MaxDiff(preb.v, v_heads, s);
            if (d_v != 0) std.debug.print("prework B={d} v maxdiff={e}\n", .{ batch, d_v });
            try std.testing.expectEqual(@as(f32, 0.0), d_v);
        }
        inline for (.{
            .{ @as(c_int, 0), key_dim, hk, dk, q_scale, preb.q },
            .{ key_dim, key_dim * 2, hk, dk, k_scale, preb.k },
        }) |case| {
            var flat = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(flat);
            const start = [_]c_int{ 0, 0, case[0] };
            const stop = [_]c_int{ batch, seq, case[1] };
            try mlx.check(mlx.mlx_slice(&flat, conv_out, &start, 3, &stop, 3, &strides3, 3, s));
            var heads = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(heads);
            const h_shape = [_]c_int{ batch, seq, case[2], case[3] };
            try mlx.check(mlx.mlx_reshape(&heads, flat, &h_shape, 4, s));
            var nrm = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(nrm);
            try mlx.check(mlx.mlx_fast_rms_norm(&nrm, heads, ones_w, 1e-6, s));
            var scaled = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(scaled);
            try mlx.check(mlx.mlx_multiply(&scaled, nrm, case[4], s));
            const dh = try attn256MaxDiff(case[5], scaled, s);
            if (dh != 0) std.debug.print("prework B={d} q/k maxdiff={e}\n", .{ batch, dh });
            try std.testing.expectEqual(@as(f32, 0.0), dh);
        }
        const ds = try attn256MaxDiff(preb.conv_state, ref_state, s);
        if (ds != 0) std.debug.print("prework B={d} conv_state maxdiff={e}\n", .{ batch, ds });
        try std.testing.expectEqual(@as(f32, 0.0), ds);
        const g_ref = try gdnGateChain(A_log, a_in, dt_bias, gate_dt, s);
        defer _ = mlx.mlx_array_free(g_ref);
        try gdnGateExpectClose(preb.g, g_ref, gate_dt, s);
        var beta_ref = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(beta_ref);
        try mlx.check(mlx.mlx_sigmoid(&beta_ref, b_in, s));
        const db = try attn256MaxDiff(preb.beta, beta_ref, s);
        if (db > 7.7e-6) std.debug.print("prework B={d} beta maxdiff={e}\n", .{ batch, db });
        try std.testing.expect(db <= 7.7e-6);
        var args1 = GdnPreworkArgs{
            .qkv = qkv,
            .qkv_off = 0,
            .qkv_stride = c_dim,
            .b = b_in,
            .b_off = 0,
            .b_stride = hv,
            .a = a_in,
            .a_off = 0,
            .a_stride = hv,
            .A_log = A_log,
            .dt_bias = dt_bias,
            .conv_state = conv_state,
            .conv_w = conv_w,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .hk = hk,
            .hv = hv,
            .dk = dk,
            .dv = dv,
            .seq = seq,
            .batch = 1,
            .gate_dtype = gate_dt,
        };
        const last: c_int = batch - 1;
        const q1 = try row0(s, qkv, last);
        defer _ = mlx.mlx_array_free(q1);
        const st1 = try row0(s, conv_state, last);
        defer _ = mlx.mlx_array_free(st1);
        const b1 = try row0(s, b_in, last);
        defer _ = mlx.mlx_array_free(b1);
        const a1 = try row0(s, a_in, last);
        defer _ = mlx.mlx_array_free(a1);
        args1.qkv = q1;
        args1.conv_state = st1;
        args1.b = b1;
        args1.a = a1;
        const pre1 = (try gdnPreworkFused(s, args1)) orelse return error.FusedDeclined;
        defer inline for (.{ pre1.q, pre1.k, pre1.v, pre1.conv_state, pre1.g, pre1.beta }) |arr| {
            _ = mlx.mlx_array_free(arr);
        };
        inline for (.{ .{ preb.q, pre1.q }, .{ preb.k, pre1.k }, .{ preb.v, pre1.v }, .{ preb.conv_state, pre1.conv_state }, .{ preb.g, pre1.g }, .{ preb.beta, pre1.beta } }) |pair| {
            const r = try row0(s, pair[0], last);
            defer _ = mlx.mlx_array_free(r);
            try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(r, pair[1], s));
        }
        const y_shape = [_]c_int{ batch, seq, hv, dv };
        const y = try attn256RandBf16Scaled(rnd, &y_shape, 8.0, s);
        defer _ = mlx.mlx_array_free(y);
        const z_shape = [_]c_int{ batch, seq, hv * dv };
        const z = try attn256RandBf16Scaled(rnd, &z_shape, 12.0, s);
        defer _ = mlx.mlx_array_free(z);
        const nw_shape = [_]c_int{dv};
        const norm_w = try attn256RandBf16(rnd, &nw_shape, s);
        defer _ = mlx.mlx_array_free(norm_w);
        const eps_arr = try mlx.newFloat(1e-6);
        defer _ = mlx.mlx_array_free(eps_arr);
        const fused = (try gdnNormGateFused(s, y, z, 0, hv * dv, norm_w, eps_arr, false, hv, dv, batch, seq)) orelse return error.FusedDeclined;
        defer _ = mlx.mlx_array_free(fused);
        const y1 = try row0(s, y, last);
        defer _ = mlx.mlx_array_free(y1);
        const z1 = try row0(s, z, last);
        defer _ = mlx.mlx_array_free(z1);
        const fused1 = (try gdnNormGateFused(s, y1, z1, 0, hv * dv, norm_w, eps_arr, false, hv, dv, 1, seq)) orelse return error.FusedDeclined;
        defer _ = mlx.mlx_array_free(fused1);
        const fr = try row0(s, fused, last);
        defer _ = mlx.mlx_array_free(fr);
        try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(fr, fused1, s));
    }
}

/// Uniform [-scale/2, scale/2) generated lazily on GPU: an f32 array keeps every mantissa bit.
fn gdnRecurRand(rnd: std.Random, shape: []const c_int, scale: f32, dt: mlx.mlx_dtype, s: mlx.mlx_stream) !mlx.mlx_array {
    var key = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(key);
    try mlx.check(mlx.mlx_random_key(&key, rnd.int(u64)));
    const lo = mlx.mlx_array_new_float(-0.5 * scale);
    defer _ = mlx.mlx_array_free(lo);
    const hi = mlx.mlx_array_new_float(0.5 * scale);
    defer _ = mlx.mlx_array_free(hi);
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_random_uniform(&out, lo, hi, shape.ptr, shape.len, dt, key, s));
    return out;
}

/// `x[:, from:to]` on axis 1, any rank.
fn gdnRecurRows(x: mlx.mlx_array, from: c_int, to: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const sh = mlx.getShape(x);
    var start: [5]c_int = @splat(0);
    var stop: [5]c_int = @splat(0);
    const strides: [5]c_int = @splat(1);
    for (sh, 0..) |d, i| stop[i] = d;
    start[1] = from;
    stop[1] = to;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice(&out, x, &start, sh.len, &stop, sh.len, &strides, sh.len, s));
    return out;
}

fn gdnRecurRef(a: mlx.mlx_array) !mlx.mlx_array {
    var r = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(r);
    try mlx.check(mlx.mlx_array_set(&r, a));
    return r;
}

/// The chain's recurrence dispatch as `gatedDeltaNetProjected` issues it at B=1:
/// y, the final state and (capturing) the per-step states.
fn gdnChainRecurrence(s: mlx.mlx_stream, pre: *const GdnPrework, state: mlx.mlx_array, hk: c_int, hv: c_int, t_len: c_int, capture: bool) ![3]mlx.mlx_array {
    const dk: c_int = 128;
    const dv: c_int = 128;
    const config = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(config);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &[_]c_int{ 1, t_len, hv, dv }, 4, .bfloat16));
    if (capture) {
        std.debug.assert(t_len >= 2);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &[_]c_int{ t_len - 1, 1, hv, dv, dk }, 5, mlx.mlx_array_dtype(state)));
    }
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &[_]c_int{ 1, hv, dv, dk }, 4, mlx.mlx_array_dtype(state)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, 32, dv, hv));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 32, 4, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "InT", mlx.mlx_array_dtype(pre.q)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "StT", mlx.mlx_array_dtype(state)));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "OutT", .bfloat16));
    inline for (.{ .{ "Dk", dk }, .{ "Dv", dv }, .{ "Hk", hk }, .{ "Hv", hv } }) |kv|
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, kv[0], kv[1]));
    const T_scalar = try mlx.newInt(t_len);
    defer _ = mlx.mlx_array_free(T_scalar);
    const seq_stride = try mlx.newInt(hv * dv * dk);
    defer _ = mlx.mlx_array_free(seq_stride);
    const ins = [_]mlx.mlx_array{ pre.q, pre.k, pre.v, pre.g, pre.beta, state, T_scalar, seq_stride };
    const vec = mlx.mlx_vector_array_new_data(&ins, if (capture) 8 else 7);
    defer _ = mlx.mlx_vector_array_free(vec);
    var outs = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outs);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outs, if (capture) try getGdnKernelSeq(false) else try getGdnKernel(false), vec, config, s));
    var r: [3]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new(), .{} };
    try mlx.check(mlx.mlx_vector_array_get(&r[0], outs, 0));
    try mlx.check(mlx.mlx_vector_array_get(&r[1], outs, if (capture) 2 else 1));
    if (capture) {
        r[2] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_vector_array_get(&r[2], outs, 1));
    }
    return r;
}

/// The gate is f32 at either width; `wide` selects the f32 state, else the bf16 state of `--qwen-gdn 16`.
fn gdnRecurParityCase(s: mlx.mlx_stream, hk: c_int, hv: c_int, t_len: c_int, folded: bool, wide: bool) !void {
    const gate_dt: mlx.mlx_dtype = .float32;
    var prng = std.Random.DefaultPrng.init(0x6D5E + @as(u64, @intCast(t_len * 131 + hv)));
    const rnd = prng.random();
    const dk: c_int = 128;
    const dv: c_int = 128;
    const c_dim = 2 * hk * dk + hv * dv;
    const value_dim = hv * dv;
    const q_scale = try bf16Scalar(1.0 / 128.0, s);
    defer _ = mlx.mlx_array_free(q_scale);
    const k_scale = try bf16Scalar(@sqrt(1.0 / 128.0), s);
    defer _ = mlx.mlx_array_free(k_scale);
    const eps_arr = try mlx.newFloat(1e-6);
    defer _ = mlx.mlx_array_free(eps_arr);
    // Wide a/b reach every branch of the gate's exp/log1p.
    const qkv = try gdnRecurRand(rnd, &.{ 1, t_len, c_dim }, 4.0, .bfloat16, s);
    defer _ = mlx.mlx_array_free(qkv);
    const z = try gdnRecurRand(rnd, &.{ 1, t_len, value_dim }, 4.0, .bfloat16, s);
    defer _ = mlx.mlx_array_free(z);
    const a_in = try gdnRecurRand(rnd, &.{ 1, t_len, hv }, 16.0, .bfloat16, s);
    defer _ = mlx.mlx_array_free(a_in);
    const b_in = try gdnRecurRand(rnd, &.{ 1, t_len, hv }, 16.0, .bfloat16, s);
    defer _ = mlx.mlx_array_free(b_in);
    const conv_state = try gdnRecurRand(rnd, &.{ 1, 3, c_dim }, 4.0, .bfloat16, s);
    defer _ = mlx.mlx_array_free(conv_state);
    const conv_w = try gdnRecurRand(rnd, &.{ c_dim, 4, 1 }, 1.0, .bfloat16, s);
    defer _ = mlx.mlx_array_free(conv_w);
    const A_log = try gdnRecurRand(rnd, &.{hv}, 2.0, .bfloat16, s);
    defer _ = mlx.mlx_array_free(A_log);
    const dt_bias = try gdnRecurRand(rnd, &.{hv}, 2.0, .bfloat16, s);
    defer _ = mlx.mlx_array_free(dt_bias);
    const norm_w = try gdnRecurRand(rnd, &.{dv}, 2.0, .bfloat16, s);
    defer _ = mlx.mlx_array_free(norm_w);
    const ssm_state = try gdnRecurRand(rnd, &.{ 1, hv, dv, dk }, 1.0, if (wide) .float32 else .bfloat16, s);
    defer _ = mlx.mlx_array_free(ssm_state);

    const geo = gdn_decode.Geometry{ .hk = hk, .hv = hv, .dk = dk, .dv = dv };
    const in = gdn_decode.Inputs{ .qkv = qkv, .a = a_in, .b = b_in, .conv_state = conv_state, .ssm_state = ssm_state, .conv_w = conv_w, .A_log = A_log, .dt_bias = dt_bias, .q_scale = q_scale, .k_scale = k_scale, .gate_dtype = gate_dt };
    const got = (try gdn_decode.step(geo, t_len, in, true, s)) orelse return error.FusedDeclined;
    defer got.deinit();

    if (folded) {
        var flags: std.ArrayList(mlx.mlx_array) = .empty;
        defer {
            for (flags.items) |f| _ = mlx.mlx_array_free(f);
            flags.deinit(testing.allocator);
        }
        const vec = mlx.mlx_vector_array_new_data(&.{ conv_state, qkv }, 2);
        defer _ = mlx.mlx_vector_array_free(vec);
        var conv_input = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(conv_input);
        try mlx.check(mlx.mlx_concatenate_axis(&conv_input, vec, 1, s));
        for ([_]bool{ false, true }) |swish| {
            var available = false;
            if (!swish) {
                try mlx.check(mlx._mlx_array_is_available(&available, qkv));
                try testing.expect(!available);
            }
            const f = (try gdn_decode.stepFold(geo, t_len, in, z, norm_w, eps_arr, swish, s)) orelse {
                // A GPU whose threadgroup limit is below the fold's width declines it and serves the unfolded
                // path; only the two-row default must fold.
                if (gdn_decode.foldDeclined(t_len) and (gdn_decode.fold_nt_override != null or t_len > 2)) return;
                return error.FoldDeclined;
            };
            defer f.deinit();
            if (!swish) {
                try mlx.check(mlx._mlx_array_is_available(&available, qkv));
                try testing.expect(!available);
            }
            const want = (try gdnNormGateFused(s, got.y, z, 0, value_dim, norm_w, eps_arr, swish, hv, dv, 1, t_len)) orelse return error.FusedDeclined;
            defer _ = mlx.mlx_array_free(want);
            try flags.append(testing.allocator, try gdnBitEqualFlag(s, want, f.gated));
            try flags.append(testing.allocator, try gdnBitEqualFlag(s, got.conv_state, f.conv_state));
            try flags.append(testing.allocator, try gdnBitEqualFlag(s, got.ssm_state, f.ssm_state));
            var t: c_int = 0;
            while (t + 1 < t_len) : (t += 1) {
                const a_row = try gdnRecurRowsAxis0(got.state_seq, t, s);
                defer _ = mlx.mlx_array_free(a_row);
                const b_row = try gdnRecurRowsAxis0(f.state_seq, t, s);
                defer _ = mlx.mlx_array_free(b_row);
                try flags.append(testing.allocator, try gdnBitEqualFlag(s, a_row, b_row));
            }
            try flags.append(testing.allocator, try gdnBitEqualFlag(s, conv_input, f.conv_input));
        }
        try gdnEvalFlags(flags.items);
        return;
    }

    var flags: std.ArrayList(mlx.mlx_array) = .empty;
    defer {
        for (flags.items) |f| _ = mlx.mlx_array_free(f);
        flags.deinit(testing.allocator);
    }

    const pre = (try gdnPreworkFused(s, .{ .gate_dtype = gate_dt, .qkv = qkv, .qkv_off = 0, .qkv_stride = c_dim, .b = b_in, .b_off = 0, .b_stride = hv, .a = a_in, .a_off = 0, .a_stride = hv, .A_log = A_log, .dt_bias = dt_bias, .conv_state = conv_state, .conv_w = conv_w, .q_scale = q_scale, .k_scale = k_scale, .hk = hk, .hv = hv, .dk = dk, .dv = dv, .seq = t_len })) orelse return error.FusedDeclined;
    defer inline for (.{ pre.q, pre.k, pre.v, pre.conv_state, pre.g, pre.beta }) |arr| {
        _ = mlx.mlx_array_free(arr);
    };
    const capture = t_len > 1;
    const ref = try gdnChainRecurrence(s, &pre, ssm_state, hk, hv, t_len, capture);
    defer for (ref) |arr| {
        if (arr.ctx != null) _ = mlx.mlx_array_free(arr);
    };
    const flat_ref = (try gdnNormGateFused(s, ref[0], z, 0, value_dim, norm_w, eps_arr, false, hv, dv, 1, t_len)) orelse return error.FusedDeclined;
    defer _ = mlx.mlx_array_free(flat_ref);
    const flat = (try gdnNormGateFused(s, got.y, z, 0, value_dim, norm_w, eps_arr, false, hv, dv, 1, t_len)) orelse return error.FusedDeclined;
    defer _ = mlx.mlx_array_free(flat);
    try flags.append(testing.allocator, try gdnBitEqualFlag(s, ref[0], got.y));
    try flags.append(testing.allocator, try gdnBitEqualFlag(s, flat_ref, flat));
    try flags.append(testing.allocator, try gdnBitEqualFlag(s, pre.conv_state, got.conv_state));
    try flags.append(testing.allocator, try gdnBitEqualFlag(s, ref[1], got.ssm_state));
    if (!capture) {
        try gdnEvalFlags(flags.items);
        return;
    }

    // Serial decode token by token: its state after token t is capture row t (the rollback
    // source), its conv state the rollback's conv slice, and after the last token the final state.
    var conv_input = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(conv_input);
    {
        const arr = [_]mlx.mlx_array{ conv_state, qkv };
        const vec = mlx.mlx_vector_array_new_data(&arr, 2);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_concatenate_axis(&conv_input, vec, 1, s));
    }
    var conv = try gdnRecurRef(conv_state);
    defer _ = mlx.mlx_array_free(conv);
    var state = try gdnRecurRef(ssm_state);
    defer _ = mlx.mlx_array_free(state);
    var t: c_int = 0;
    while (t < t_len) : (t += 1) {
        var row: [3]mlx.mlx_array = undefined;
        inline for (.{ qkv, a_in, b_in }, 0..) |x, i| row[i] = try gdnRecurRows(x, t, t + 1, s);
        defer for (row) |arr| {
            _ = mlx.mlx_array_free(arr);
        };
        var one_in = in;
        one_in.qkv = row[0];
        one_in.a = row[1];
        one_in.b = row[2];
        one_in.conv_state = conv;
        one_in.ssm_state = state;
        const one = (try gdn_decode.step(geo, 1, one_in, true, s)) orelse return error.FusedDeclined;
        defer one.deinit();
        _ = mlx.mlx_array_free(conv);
        conv = try gdnRecurRef(one.conv_state);
        _ = mlx.mlx_array_free(state);
        state = try gdnRecurRef(one.ssm_state);
        const y_t = try gdnRecurRows(got.y, t, t + 1, s);
        defer _ = mlx.mlx_array_free(y_t);
        try flags.append(testing.allocator, try gdnBitEqualFlag(s, y_t, one.y));
        if (t + 1 == t_len) {
            try flags.append(testing.allocator, try gdnBitEqualFlag(s, got.ssm_state, state));
            try flags.append(testing.allocator, try gdnBitEqualFlag(s, got.conv_state, conv));
            break;
        }
        var row_t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(row_t);
        const seq_view = try gdnRecurRowsAxis0(got.state_seq, t, s);
        defer _ = mlx.mlx_array_free(seq_view);
        try mlx.check(mlx.mlx_reshape(&row_t, seq_view, &[_]c_int{ 1, hv, dv, dk }, 4, s));
        try flags.append(testing.allocator, try gdnBitEqualFlag(s, row_t, state));
        const conv_t = try gdnRecurRows(conv_input, 1 + t, 4 + t, s);
        defer _ = mlx.mlx_array_free(conv_t);
        try flags.append(testing.allocator, try gdnBitEqualFlag(s, conv_t, conv));
    }
    try gdnEvalFlags(flags.items);
}

/// `x[i]` on axis 0, kept as a leading 1.
fn gdnRecurRowsAxis0(x: mlx.mlx_array, i: c_int, s: mlx.mlx_stream) !mlx.mlx_array {
    const sh = mlx.getShape(x);
    var start: [5]c_int = @splat(0);
    var stop: [5]c_int = @splat(0);
    const strides: [5]c_int = @splat(1);
    for (sh, 0..) |d, k| stop[k] = d;
    start[0] = i;
    stop[0] = i + 1;
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_slice(&out, x, &start, sh.len, &stop, sh.len, &strides, sh.len, s));
    return out;
}

/// Both arms of one GDN layer call on twin entries; asserts the fused arm engaged the
/// same bytes as the chain and returns its output.
fn gdnRecurArms(xfm: *Trunk, la: *const LinearAttnWeights, chain: *SSMCacheEntry, fused: *SSMCacheEntry, x: mlx.mlx_array, seq: c_int, capture: bool) !mlx.mlx_array {
    const s = xfm.s;
    xfm.spec_capture_ssm = capture;
    defer xfm.spec_capture_ssm = false;
    defer gdn_decode_recur_override = null;
    gdn_decode_recur_override = false;
    const out_chain = try gatedDeltaNetProjected(xfm, x, la, chain, 0, 1, seq, seq > 1, null, false);
    defer _ = mlx.mlx_array_free(out_chain);
    const engaged = if (seq == 1) &gdn_decode_recur_engaged else &gdn_verify_recur_engaged;
    engaged.* = false;
    gdn_verify_fold_engaged = false;
    gdn_decode_recur_override = true;
    const out = try gatedDeltaNetProjected(xfm, x, la, fused, 0, 1, seq, seq > 1, null, false);
    errdefer _ = mlx.mlx_array_free(out);
    try testing.expect(engaged.*);
    if (capture and gdnVerifyFoldFor(seq) and !gdn_decode.foldDeclined(seq)) try testing.expect(gdn_verify_fold_engaged);
    var flags: std.ArrayList(mlx.mlx_array) = .empty;
    defer {
        for (flags.items) |f| _ = mlx.mlx_array_free(f);
        flags.deinit(testing.allocator);
    }
    try flags.append(testing.allocator, try gdnBitEqualFlag(s, out_chain, out));
    try flags.append(testing.allocator, try gdnBitEqualFlag(s, chain.conv_state, fused.conv_state));
    try flags.append(testing.allocator, try gdnBitEqualFlag(s, chain.ssm_state, fused.ssm_state));
    if (capture) {
        try flags.append(testing.allocator, try gdnBitEqualFlag(s, chain.spec_conv_input, fused.spec_conv_input));
        // Capture verifies outside `gdnVerifyFoldFor` store only their final state and rollback replays.
        const replays = !gdnVerifyFoldFor(seq) or gdn_decode.foldDeclined(seq);
        try testing.expectEqual(replays, fused.spec_replay.held());
        try testing.expectEqual(replays, fused.spec_state_seq.ctx == null);
        var i: c_int = 0;
        while (!replays and i + 1 < seq) : (i += 1) {
            const ra = try gdnRecurRowsAxis0(chain.spec_state_seq, i, s);
            defer _ = mlx.mlx_array_free(ra);
            const rb = try gdnRecurRowsAxis0(fused.spec_state_seq, i, s);
            defer _ = mlx.mlx_array_free(rb);
            try flags.append(testing.allocator, try gdnBitEqualFlag(s, ra, rb));
        }
    }
    try gdnEvalFlags(flags.items);
    return out;
}

/// The gate is f32 at either width; `wide` selects the f32 state, else the bf16 state of `--qwen-gdn 16`.
fn gdnRecurLayerCase(wide: bool, projs: []const GdnProjections) !void {
    for (projs) |proj| {
        if (proj != .dense) {
            try mlx.requireGpu();
            break;
        }
    }
    const s = mlx.gpuStream();
    gdn_prework_override = true;
    defer gdn_prework_override = null;
    gdn_decode_fused_override = true;
    defer gdn_decode_fused_override = null;
    var cache = try KVCache.init(testing.allocator, 0);
    defer cache.deinit();
    var xfm = std.mem.zeroInit(Trunk, .{ .s = s, .allocator = testing.allocator, .cache = cache });
    defer inline for (.{ &qwen4_state.of(&xfm).gdn_q_scale, &qwen4_state.of(&xfm).gdn_k_scale, &qwen4_state.of(&xfm).gdn_eps }) |p| {
        if (p.*) |arr| _ = mlx.mlx_array_free(arr);
    };
    // The served geometry (Hk 16, Hv 48, 128-wide heads, sigmoid out gate) over a narrow hidden.
    const hk: c_int = 16;
    const hv: c_int = 48;
    const hidden: c_int = 128;
    const c_dim: c_int = 2 * hk * 128 + hv * 128;
    xfm.config.linear_num_key_heads = @intCast(hk);
    xfm.config.linear_num_value_heads = @intCast(hv);
    xfm.config.linear_key_head_dim = 128;
    xfm.config.linear_value_head_dim = 128;
    xfm.config.linear_conv_kernel_dim = 4;
    xfm.config.rms_norm_eps = 1e-6;
    xfm.config.kda_sigmoid_out_gate = true;
    xfm.config.gdn_state_f32 = wide;
    var prng = std.Random.DefaultPrng.init(0x6D5E1);
    const rnd = prng.random();
    const la = LinearAttnWeights{
        .qkv_w = try gdnRecurRand(rnd, &.{ hidden, c_dim }, 0.5, .bfloat16, s),
        .qkv_s = .{},
        .qkv_b = .{},
        .z_w = try gdnRecurRand(rnd, &.{ hidden, hv * 128 }, 0.5, .bfloat16, s),
        .z_s = .{},
        .z_b = .{},
        .a_w = try gdnRecurRand(rnd, &.{ hidden, hv }, 2.0, .bfloat16, s),
        .a_s = .{},
        .a_b = .{},
        .b_w = try gdnRecurRand(rnd, &.{ hidden, hv }, 2.0, .bfloat16, s),
        .b_s = .{},
        .b_b = .{},
        .conv1d_w = try gdnRecurRand(rnd, &.{ c_dim, 4, 1 }, 1.0, .bfloat16, s),
        .A_log = try gdnRecurRand(rnd, &.{hv}, 2.0, .bfloat16, s),
        .dt_bias = try gdnRecurRand(rnd, &.{hv}, 2.0, .bfloat16, s),
        .norm_w = try gdnRecurRand(rnd, &.{128}, 2.0, .bfloat16, s),
        .out_w = try gdnRecurRand(rnd, &.{ hv * 128, hidden }, 0.1, .bfloat16, s),
        .out_s = .{},
        .out_b = .{},
    };
    const dense = [_]mlx.mlx_array{ la.qkv_w, la.z_w, la.a_w, la.b_w, la.conv1d_w, la.A_log, la.dt_bias, la.norm_w, la.out_w };
    defer for (dense) |arr| {
        _ = mlx.mlx_array_free(arr);
    };
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var held: std.ArrayList(mlx.mlx_array) = .empty;
    defer {
        for (held.items) |a| _ = mlx.mlx_array_free(a);
        held.deinit(testing.allocator);
    }
    var has_trellis = false;
    var has_stacked = false;
    for (projs) |proj| {
        if (proj != .dense) has_trellis = true;
        if (proj == .stacked) has_stacked = true;
    }
    var banks: [3]trunk_stq.Triple = undefined;
    var stack: ?sushi_trellis.linear.Shared = null;
    if (has_trellis) {
        xfm.config.trunk_quant = sushi_trellis.format.Decode.tabled(.spec1, .w15);
        const dims = [3][2]usize{ .{ @intCast(hidden), @intCast(c_dim) }, .{ @intCast(hidden), @intCast(hv * 128) }, .{ @intCast(hv * 128), @intCast(hidden) } };
        for (dims, &banks) |d, *slot| {
            slot.* = try (try trunk_stq.TestBank.init(arena.allocator(), rnd, d[0], d[1], 48)).triple(s);
            try held.appendSlice(testing.allocator, &.{ slot.w, slot.s, slot.b });
        }
        if (has_stacked) stack = try trunk_stq.fuse(&.{ &banks[0], &banks[1] }, &held, testing.allocator, s);
    }
    const conv0 = try gdnRecurRand(rnd, &.{ 1, 3, c_dim }, 4.0, .bfloat16, s);
    defer _ = mlx.mlx_array_free(conv0);
    const state0 = try gdnRecurRand(rnd, &.{ 1, hv, 128, 128 }, 1.0, if (wide) .float32 else .bfloat16, s);
    defer _ = mlx.mlx_array_free(state0);
    // The widest verify the engine plans for this trunk, where every row still has its decode tick's bits.
    const rows_max = verifyRowsMax(&xfm.config) orelse gdn_decode.MAX_SEQ;
    const widest: c_int = @min(gdn_decode.MAX_SEQ, @as(c_int, @intCast(rows_max)));
    const seqs = [_]c_int{ 1, 2, 3, widest };

    for (projs) |proj| {
        var proj_la = la;
        if (proj != .dense) {
            proj_la.qkv_w = banks[0].w;
            proj_la.qkv_s = banks[0].s;
            proj_la.qkv_b = banks[0].b;
            proj_la.z_w = banks[1].w;
            proj_la.z_s = banks[1].s;
            proj_la.z_b = banks[1].b;
            proj_la.out_w = banks[2].w;
            proj_la.out_s = banks[2].s;
            proj_la.out_b = banks[2].b;
            proj_la.qkvz_stack = if (proj == .stacked) stack else null;
        }
        try bindLinears(&proj_la, &xfm.config);
        var chain = SSMCacheEntry{ .conv_state = try gdnRecurRef(conv0), .ssm_state = try gdnRecurRef(state0), .initialized = true };
        var fused = SSMCacheEntry{ .conv_state = try gdnRecurRef(conv0), .ssm_state = try gdnRecurRef(state0), .initialized = true };
        defer inline for (.{ &chain, &fused }) |e| {
            ssmFreeSpecCapture(e);
            _ = mlx.mlx_array_free(e.conv_state);
            _ = mlx.mlx_array_free(e.ssm_state);
        };
        for (seqs, 0..) |seq, si| {
            if (si > 0 and seq <= seqs[si - 1]) continue;
            // A decode step between verifies, as the engine runs them.
            {
                const x = try gdnRecurRand(rnd, &.{ 1, 1, hidden }, 2.0, .bfloat16, s);
                defer _ = mlx.mlx_array_free(x);
                _ = mlx.mlx_array_free(try gdnRecurArms(&xfm, &proj_la, &chain, &fused, x, 1, false));
            }
            if (seq == 1) continue;
            var serial = SSMCacheEntry{ .conv_state = try gdnRecurRef(fused.conv_state), .ssm_state = try gdnRecurRef(fused.ssm_state), .initialized = true };
            defer {
                ssmFreeSpecCapture(&serial);
                _ = mlx.mlx_array_free(serial.conv_state);
                _ = mlx.mlx_array_free(serial.ssm_state);
            }
            const x = try gdnRecurRand(rnd, &.{ 1, seq, hidden }, 2.0, .bfloat16, s);
            defer _ = mlx.mlx_array_free(x);
            const out = try gdnRecurArms(&xfm, &proj_la, &chain, &fused, x, seq, true);
            defer _ = mlx.mlx_array_free(out);

            // Accepting rows 0..j rolls back to what serial decode of those rows holds.
            var rb_flags: std.ArrayList(mlx.mlx_array) = .empty;
            defer {
                for (rb_flags.items) |f| _ = mlx.mlx_array_free(f);
                rb_flags.deinit(testing.allocator);
            }
            var j: c_int = 0;
            while (j < seq) : (j += 1) {
                const x_j = try gdnRecurRows(x, j, j + 1, s);
                defer _ = mlx.mlx_array_free(x_j);
                gdn_decode_recur_override = true;
                defer gdn_decode_recur_override = null;
                const out_j = try gatedDeltaNetProjected(&xfm, x_j, &proj_la, &serial, 0, 1, 1, false, null, false);
                defer _ = mlx.mlx_array_free(out_j);
                const row_j = try gdnRecurRows(out, j, j + 1, s);
                defer _ = mlx.mlx_array_free(row_j);
                try rb_flags.append(testing.allocator, try gdnBitEqualFlag(s, row_j, out_j));
                if (j + 1 == seq) {
                    try rb_flags.append(testing.allocator, try gdnBitEqualFlag(s, fused.ssm_state, serial.ssm_state));
                    try rb_flags.append(testing.allocator, try gdnBitEqualFlag(s, fused.conv_state, serial.conv_state));
                    break;
                }
                for ([_]*SSMCacheEntry{ &chain, &fused }) |e| {
                    var back = SSMCacheEntry{
                        .conv_state = try gdnRecurRef(e.conv_state),
                        .ssm_state = try gdnRecurRef(e.ssm_state),
                        .initialized = true,
                        .spec_state_seq = if (e.spec_state_seq.ctx != null) try gdnRecurRef(e.spec_state_seq) else .{ .ctx = null },
                        .spec_conv_input = try gdnRecurRef(e.spec_conv_input),
                    };
                    if (gdn_decode.replayConst(&e.spec_replay)) |src_rep| {
                        var rep = src_rep.*;
                        rep.pre_state = try gdnRecurRef(rep.pre_state);
                        try gdn_decode.replaySlot(&back.spec_replay).hold(rep.pre_state, rep.geo, .{
                            .qkv = .{},
                            .a = rep.a,
                            .b = rep.b,
                            .conv_state = .{},
                            .ssm_state = rep.pre_state,
                            .conv_w = rep.conv_w,
                            .A_log = rep.A_log,
                            .dt_bias = rep.dt_bias,
                            .q_scale = rep.q_scale,
                            .k_scale = rep.k_scale,
                            .gate_dtype = rep.gate_dtype,
                        });
                    }
                    defer {
                        ssmFreeSpecCapture(&back);
                        _ = mlx.mlx_array_free(back.conv_state);
                        _ = mlx.mlx_array_free(back.ssm_state);
                    }
                    try ssmRollbackFromCapture(&back, @intCast(j), @intCast(seq), s);
                    try rb_flags.append(testing.allocator, try gdnBitEqualFlag(s, back.ssm_state, serial.ssm_state));
                    try rb_flags.append(testing.allocator, try gdnBitEqualFlag(s, back.conv_state, serial.conv_state));
                }
            }
            try gdnEvalFlags(rb_flags.items);
            ssmFreeSpecCapture(&chain);
            ssmFreeSpecCapture(&fused);
        }
    }
}

const GdnDecayRoute = enum { chain, prework_chain, decode, verify, fold, prefill };

/// Per head: the gate input `a` (dt_bias 0) and A_log. Every exact gate lies in (0.5, 1); the slow ones
/// sit inside bf16's rounding to 1.0 or to its 2^-8 grid.
const gdn_decay_a = [8]f32{ -8, -7, -6, -9, -5, -2, 0, -10 };
const gdn_decay_A_log = [8]f32{ 0, 0, 0, -1, 0, 0, 0, 0 };
/// Divisible by every width 1..MAX_SEQ.
const gdn_decay_steps: c_int = 240;

fn gdnDecayGate(head: usize) f64 {
    const sp = @log(1.0 + @exp(@as(f64, gdn_decay_a[head])));
    return @exp(-@exp(@as(f64, gdn_decay_A_log[head])) * sp);
}

fn gdnDecayHost(arr: mlx.mlx_array, s: mlx.mlx_stream) ![]f32 {
    var f = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(f);
    try mlx.check(mlx.mlx_astype(&f, arr, .float32, s));
    try mlx.check(mlx.mlx_array_eval(f));
    const p = mlx.mlx_array_data_float32(f) orelse return error.InvalidDtype;
    return testing.allocator.dupe(f32, p[0..mlx.mlx_array_size(f)]);
}

/// `state0` decayed by `steps` exact gates: with q, k and v all zero the recurrence is `state *= g`.
fn gdnDecayExpectExact(state0: []const f32, got: []const f32, hv: usize, steps: usize, tol: f64) !void {
    const per_head = state0.len / hv;
    for (0..hv) |h| {
        const decay = std.math.pow(f64, gdnDecayGate(h), @floatFromInt(steps));
        for (0..per_head) |i| {
            const want = @as(f64, state0[h * per_head + i]) * decay;
            const have = @as(f64, got[h * per_head + i]);
            if (@abs(have - want) > tol * @abs(want) + 1e-9) {
                std.debug.print("head {d} elem {d} steps {d}: got {e} want {e}\n", .{ h, i, steps, have, want });
                return error.TestExpectedApproxEqRel;
            }
        }
    }
}

fn gdnDecayEqualBits(a: []const f32, b: []const f32) !void {
    try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(a), std.mem.sliceAsBytes(b));
}

fn gdnDecayClose(a: []const f32, b: []const f32, tol: f64) !void {
    for (a, b) |x, y| try testing.expect(@abs(@as(f64, x) - @as(f64, y)) <= tol * @abs(@as(f64, x)) + 1e-9);
}

/// Final state (and, when capturing, the last call's captured rows) after `gdn_decay_steps` tokens in
/// calls of `per_call`, on the layer path `route` selects. Row j of the last call holds the state after
/// token j of that call.
fn gdnDecayRun(xfm: *Trunk, la: *const LinearAttnWeights, route: GdnDecayRoute, per_call: c_int, state0: mlx.mlx_array, conv_dim: c_int, rows: *[]f32) ![]f32 {
    const s = xfm.s;
    gdn_prework_override = route != .chain;
    defer gdn_prework_override = null;
    gdn_decode_recur_override = route == .decode or route == .verify or route == .fold;
    defer gdn_decode_recur_override = null;
    gdn_verify_fold_override = route == .fold;
    defer gdn_verify_fold_override = null;
    gdn_decode_recur_engaged = false;
    gdn_verify_recur_engaged = false;
    gdn_verify_fold_engaged = false;
    xfm.spec_capture_ssm = route == .verify or route == .fold;
    defer xfm.spec_capture_ssm = false;

    var entry = SSMCacheEntry{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = true };
    defer {
        ssmFreeSpecCapture(&entry);
        _ = mlx.mlx_array_free(entry.conv_state);
        _ = mlx.mlx_array_free(entry.ssm_state);
    }
    try mlx.check(mlx.mlx_zeros(&entry.conv_state, &[_]c_int{ 1, 3, conv_dim }, 3, .bfloat16, s));
    try mlx.check(mlx.mlx_astype(&entry.ssm_state, state0, xfm.config.gdnStateDtype(), s));

    var ones = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ones);
    try mlx.check(mlx.mlx_ones(&ones, &[_]c_int{ 1, per_call, 128 }, 3, .bfloat16, s));
    var call: c_int = 0;
    while (call < @divExact(gdn_decay_steps, per_call)) : (call += 1) {
        _ = mlx.mlx_array_free(try gatedDeltaNetProjected(xfm, ones, la, &entry, 0, 1, per_call, route == .prefill, null, false));
    }
    switch (route) {
        .decode => try testing.expect(gdn_decode_recur_engaged),
        .verify => try testing.expect(gdn_verify_recur_engaged),
        .fold => try testing.expect(gdn_verify_fold_engaged or gdn_decode.foldDeclined(per_call)),
        else => {},
    }
    rows.* = if (entry.spec_state_seq.ctx != null) try gdnDecayHost(entry.spec_state_seq, s) else &.{};
    return gdnDecayHost(entry.ssm_state, s);
}

/// The gate is f32 either way. An f32 state forgets at the exact rate; a bf16 state rounds a slow head's
/// decay away (its step is under half a bf16 ulp), so only the routes' agreement is asserted there.
fn gdnDecayCase(state_f32: bool) !void {
    const s = mlx.gpuStream();
    var cache = try KVCache.init(testing.allocator, 0);
    defer cache.deinit();
    var xfm = std.mem.zeroInit(Trunk, .{ .s = s, .allocator = testing.allocator, .cache = cache });
    defer inline for (.{ &qwen4_state.of(&xfm).gdn_q_scale, &qwen4_state.of(&xfm).gdn_k_scale, &qwen4_state.of(&xfm).gdn_eps, &qwen4_state.of(&xfm).gdn_ones_w }) |p| {
        if (p.*) |arr| _ = mlx.mlx_array_free(arr);
    };
    const hk: c_int = 2;
    const hv: c_int = 8;
    const hidden: c_int = 128;
    const c_dim: c_int = 2 * hk * 128 + hv * 128;
    xfm.config.linear_num_key_heads = @intCast(hk);
    xfm.config.linear_num_value_heads = @intCast(hv);
    xfm.config.linear_key_head_dim = 128;
    xfm.config.linear_value_head_dim = 128;
    xfm.config.linear_conv_kernel_dim = 4;
    xfm.config.rms_norm_eps = 1e-6;
    xfm.config.gdn_state_f32 = state_f32;

    // Zero q/k/v projections and a ones input make `a` the column sum of a_w: each head's gate input is
    // exact and the recurrence reduces to state *= g.
    var a_w_host: [128 * 8]f32 = undefined;
    for (0..128) |r| for (0..8) |h| {
        a_w_host[r * 8 + h] = gdn_decay_a[h] / 128.0;
    };
    const a_w_f32 = try mlx.newData(&a_w_host, &[_]c_int{ hidden, hv }, .float32);
    defer _ = mlx.mlx_array_free(a_w_f32);
    var a_w = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&a_w, a_w_f32, .bfloat16, s));
    const A_log_f32 = try mlx.newData(&gdn_decay_A_log, &[_]c_int{hv}, .float32);
    defer _ = mlx.mlx_array_free(A_log_f32);
    var A_log = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_astype(&A_log, A_log_f32, .bfloat16, s));
    var zeros: [5]mlx.mlx_array = undefined;
    const zero_shapes = [5][2]c_int{ .{ hidden, c_dim }, .{ hidden, hv * 128 }, .{ hidden, hv }, .{ hv * 128, hidden }, .{ hv, 0 } };
    for (&zeros, zero_shapes, 0..) |*z, sh, i| {
        z.* = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_zeros(z, &sh, if (i == 4) 1 else 2, .bfloat16, s));
    }
    var ones_norm = mlx.mlx_array_new();
    try mlx.check(mlx.mlx_ones(&ones_norm, &[_]c_int{128}, 1, .bfloat16, s));
    var prng = std.Random.DefaultPrng.init(0xDECA7);
    var la = LinearAttnWeights{
        .qkv_w = zeros[0],
        .qkv_s = .{},
        .qkv_b = .{},
        .z_w = zeros[1],
        .z_s = .{},
        .z_b = .{},
        .a_w = a_w,
        .a_s = .{},
        .a_b = .{},
        .b_w = zeros[2],
        .b_s = .{},
        .b_b = .{},
        .conv1d_w = try gdnRecurRand(prng.random(), &.{ c_dim, 4, 1 }, 1.0, .bfloat16, s),
        .A_log = A_log,
        .dt_bias = zeros[4],
        .norm_w = ones_norm,
        .out_w = zeros[3],
        .out_s = .{},
        .out_b = .{},
    };
    try bindLinears(&la, &xfm.config);
    defer inline for (.{ la.qkv_w, la.z_w, la.a_w, la.b_w, la.conv1d_w, la.A_log, la.dt_bias, la.norm_w, la.out_w }) |arr| {
        _ = mlx.mlx_array_free(arr);
    };
    const state0 = try gdnRecurRand(prng.random(), &.{ 1, hv, 128, 128 }, 1.0, .bfloat16, s);
    defer _ = mlx.mlx_array_free(state0);
    const start = try gdnDecayHost(state0, s);
    defer testing.allocator.free(start);

    const Case = struct { route: GdnDecayRoute, per_call: c_int };
    const cases = [_]Case{
        .{ .route = .chain, .per_call = 1 },
        .{ .route = .prework_chain, .per_call = 1 },
        .{ .route = .decode, .per_call = 1 },
        .{ .route = .verify, .per_call = 2 },
        .{ .route = .verify, .per_call = 3 },
        .{ .route = .verify, .per_call = 8 },
        .{ .route = .fold, .per_call = 2 },
        .{ .route = .prefill, .per_call = gdn_decay_steps },
    };
    var finals: [cases.len][]f32 = undefined;
    var made: usize = 0;
    defer for (finals[0..made]) |f| testing.allocator.free(f);
    for (cases, 0..) |c, i| {
        var rows: []f32 = &.{};
        defer if (rows.len > 0) testing.allocator.free(rows);
        finals[i] = try gdnDecayRun(&xfm, &la, c.route, c.per_call, state0, c_dim, &rows);
        made += 1;
        if (state_f32) try gdnDecayExpectExact(start, finals[i], hv, @intCast(gdn_decay_steps), 1e-3);
        // Row j of the last call is the state after that many tokens: the rollback source.
        var j: usize = 0;
        while (state_f32 and rows.len > 0 and j + 1 < @as(usize, @intCast(c.per_call))) : (j += 1) {
            try gdnDecayExpectExact(start, rows[j * start.len ..][0..start.len], hv, @as(usize, @intCast(gdn_decay_steps - c.per_call)) + j + 1, 1e-3);
        }
    }
    // The fused arms share one gate formula and the chain arms MLX's: bit-equal inside a family.
    for (finals[3..7]) |f| try gdnDecayEqualBits(finals[2], f);
    try gdnDecayEqualBits(finals[1], finals[2]);
    // A prefill chunk holds its state in f32 across tokens; a bf16 state rounds it every token.
    if (state_f32) try gdnDecayEqualBits(finals[0], finals[7]);
    // Across families, precise::exp against MLX's exp differ by ulps of g, not a bf16 step.
    if (state_f32) try gdnDecayClose(finals[0], finals[2], 1e-4);
}

fn conv1dTailRetentionDelta(batch: c_int, seq: c_int, cdim: c_int, kernel: c_int) !usize {
    const t = std.testing;
    const s = mlx.gpuStream();
    const saved = ssm_cache.compact_conv_state_override;
    ssm_cache.compact_conv_state_override = true;
    defer ssm_cache.compact_conv_state_override = saved;
    var xfm: Trunk = undefined;
    xfm.s = s;
    xfm.spec_capture_ssm = false;
    xfm.arch_state = .{};

    var prng = std.Random.DefaultPrng.init(0xC0A1_7A11);
    const x = try attn256RandBf16(prng.random(), &[_]c_int{ batch, seq, cdim }, s);
    var x_live = true;
    defer if (x_live) {
        _ = mlx.mlx_array_free(x);
    };
    var w = mlx.mlx_array_new();
    var w_live = true;
    defer if (w_live) {
        _ = mlx.mlx_array_free(w);
    };
    const wshape = [_]c_int{ cdim, kernel, 1 };
    try mlx.check(mlx.mlx_ones(&w, &wshape, 3, .bfloat16, s));

    var entry: SSMCacheEntry = .{
        .conv_state = mlx.mlx_array_new(),
        .ssm_state = mlx.mlx_array_new(),
        .initialized = false,
    };
    defer {
        _ = mlx.mlx_array_free(entry.conv_state);
        _ = mlx.mlx_array_free(entry.ssm_state);
    }

    _ = mlx.mlx_synchronize(s);
    _ = mlx.mlx_clear_cache();
    var baseline: usize = 0;
    _ = mlx.mlx_get_active_memory(&baseline);

    const out = try conv1dWithCache(&xfm, x, w, null, &entry, batch, cdim, kernel, false);
    var out_live = true;
    defer if (out_live) {
        _ = mlx.mlx_array_free(out);
    };
    try mlx.check(mlx.mlx_array_eval(out));
    try mlx.check(mlx.mlx_array_eval(entry.conv_state));
    out_live = false;
    x_live = false;
    w_live = false;
    _ = mlx.mlx_array_free(out);
    _ = mlx.mlx_array_free(x);
    _ = mlx.mlx_array_free(w);
    _ = mlx.mlx_synchronize(s);
    _ = mlx.mlx_clear_cache();
    var after: usize = 0;
    _ = mlx.mlx_get_active_memory(&after);
    const delta = if (after > baseline) after - baseline else 0;
    try t.expect(entry.initialized);
    const keep = kernel - 1;
    const sh = mlx.getShape(entry.conv_state);
    try t.expectEqual(@as(c_int, batch), sh[0]);
    try t.expectEqual(keep, sh[1]);
    try t.expectEqual(cdim, sh[2]);
    return delta;
}

fn conv1dBitCopy(batch: c_int, seq: c_int, cdim: c_int, kernel: c_int, compact: bool, s: mlx.mlx_stream) !struct { out: mlx.mlx_array, conv_state: mlx.mlx_array } {
    const saved = ssm_cache.compact_conv_state_override;
    ssm_cache.compact_conv_state_override = compact;
    defer ssm_cache.compact_conv_state_override = saved;

    var xfm: Trunk = undefined;
    xfm.s = s;
    xfm.spec_capture_ssm = false;
    xfm.arch_state = .{};
    var prng = std.Random.DefaultPrng.init(0xB17E_C0DE);
    const x = try attn256RandBf16(prng.random(), &[_]c_int{ batch, seq, cdim }, s);
    defer _ = mlx.mlx_array_free(x);
    var w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w);
    const wshape = [_]c_int{ cdim, kernel, 1 };
    try mlx.check(mlx.mlx_ones(&w, &wshape, 3, .bfloat16, s));
    var entry: SSMCacheEntry = .{
        .conv_state = mlx.mlx_array_new(),
        .ssm_state = mlx.mlx_array_new(),
        .initialized = false,
    };
    errdefer _ = mlx.mlx_array_free(entry.conv_state);
    defer _ = mlx.mlx_array_free(entry.ssm_state);
    const out = try conv1dWithCache(&xfm, x, w, null, &entry, batch, cdim, kernel, true);
    return .{ .out = out, .conv_state = entry.conv_state };
}

fn conv1dTwoChunk(batch: c_int, t1: c_int, t2: c_int, cdim: c_int, kernel: c_int, compact: bool, s: mlx.mlx_stream) !struct { out: mlx.mlx_array, conv_state: mlx.mlx_array } {
    const saved = ssm_cache.compact_conv_state_override;
    ssm_cache.compact_conv_state_override = compact;
    defer ssm_cache.compact_conv_state_override = saved;

    var xfm: Trunk = undefined;
    xfm.s = s;
    xfm.spec_capture_ssm = false;
    xfm.arch_state = .{};
    var prng = std.Random.DefaultPrng.init(0xA11C_EDED);
    const x1 = try attn256RandBf16(prng.random(), &[_]c_int{ batch, t1, cdim }, s);
    defer _ = mlx.mlx_array_free(x1);
    const x2 = try attn256RandBf16(prng.random(), &[_]c_int{ batch, t2, cdim }, s);
    defer _ = mlx.mlx_array_free(x2);
    var w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(w);
    const wshape = [_]c_int{ cdim, kernel, 1 };
    try mlx.check(mlx.mlx_ones(&w, &wshape, 3, .bfloat16, s));
    var entry: SSMCacheEntry = .{
        .conv_state = mlx.mlx_array_new(),
        .ssm_state = mlx.mlx_array_new(),
        .initialized = false,
    };
    errdefer _ = mlx.mlx_array_free(entry.conv_state);
    defer _ = mlx.mlx_array_free(entry.ssm_state);
    const out1 = try conv1dWithCache(&xfm, x1, w, null, &entry, batch, cdim, kernel, true);
    _ = mlx.mlx_array_free(out1);
    const out2 = try conv1dWithCache(&xfm, x2, w, null, &entry, batch, cdim, kernel, true);
    return .{ .out = out2, .conv_state = entry.conv_state };
}

pub fn prepareSharedConstants(self: *Trunk) !void {
    const cfg = &self.config;
    if (cfg.linear_num_key_heads == 0 or cfg.linear_key_head_dim == 0) return;
    const qs = qwen4_state.of(self);
    const need_zs = qs.gdn_zero_state == null and cfg.linear_num_value_heads > 0 and cfg.linear_value_head_dim > 0 and cfg.linear_key_head_dim > 0;
    const need_zc = qs.gdn_zero_conv == null and cfg.linear_conv_kernel_dim > 1;
    if (qs.gdn_q_scale != null and qs.gdn_k_scale != null and qs.gdn_ones_w != null and qs.gdn_eps != null and !need_zs and !need_zc) return;
    if (mlx.engine.planActive()) return error.CacheFillDry;
    const owned = mlx.engine.widePhase();
    defer owned.end();
    const s = self.s;
    const scope = mlx.engine.enter(s);
    defer scope.end();
    if (qs.gdn_q_scale == null or qs.gdn_k_scale == null) {
        const inv_scale = 1.0 / @as(f32, @floatFromInt(cfg.linear_key_head_dim));
        if (qs.gdn_q_scale == null) qs.gdn_q_scale = try bf16Scalar(inv_scale, s);
        if (qs.gdn_k_scale == null) qs.gdn_k_scale = try bf16Scalar(@sqrt(inv_scale), s);
    }
    if (qs.gdn_ones_w == null) {
        const ones_shape = [_]c_int{@intCast(cfg.linear_key_head_dim)};
        var w = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(w);
        try mlx.check(mlx.mlx_ones(&w, &ones_shape, 1, .bfloat16, s));
        qs.gdn_ones_w = w;
    }
    if (qs.gdn_eps == null) {
        qs.gdn_eps = try mlx.newFloat(cfg.rms_norm_eps);
    }
    if (need_zs) {
        const zs_shape = [_]c_int{ 1, @intCast(cfg.linear_num_value_heads), @intCast(cfg.linear_value_head_dim), @intCast(cfg.linear_key_head_dim) };
        var zs = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(zs);
        try mlx.check(mlx.mlx_zeros(&zs, &zs_shape, 4, cfg.gdnStateDtype(), s));
        try mlx.check(mlx.mlx_array_eval(zs));
        qs.gdn_zero_state = zs;
    }
    if (need_zc) {
        const km1: c_int = @intCast(cfg.linear_conv_kernel_dim - 1);
        const key_dim: c_int = @intCast(cfg.linear_key_head_dim * cfg.linear_num_key_heads);
        const value_dim: c_int = @intCast(cfg.linear_value_head_dim * cfg.linear_num_value_heads);
        const conv_dim: c_int = key_dim * 2 + value_dim;
        const zc_shape = [_]c_int{ 1, km1, conv_dim };
        var zc = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(zc);
        try mlx.check(mlx.mlx_zeros(&zc, &zc_shape, 3, .bfloat16, s));
        try mlx.check(mlx.mlx_array_eval(zc));
        qs.gdn_zero_conv = zc;
    }
}

fn getGdnEps(self: *Trunk) !CachedScalar {
    if (qwen4_state.ofConst(self).gdn_eps) |eps| return .{ .arr = eps, .owned = false };
    const scope = mlx.engine.enter(self.s);
    defer scope.end();
    const eps = try mlx.newFloat(self.config.rms_norm_eps);
    if (mlx.engine.planActive()) return .{ .arr = eps, .owned = true };
    qwen4_state.of(self).gdn_eps = eps;
    return .{ .arr = eps, .owned = false };
}

fn getGdnOnesW(self: *Trunk, dk: c_int) !CachedScalar {
    if (qwen4_state.ofConst(self).gdn_ones_w) |w| return .{ .arr = w, .owned = false };
    const ones_shape = [_]c_int{dk};
    var w = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(w);
    try mlx.check(mlx.mlx_ones(&w, &ones_shape, 1, .bfloat16, self.s));
    if (mlx.engine.planActive()) return .{ .arr = w, .owned = true };
    qwen4_state.of(self).gdn_ones_w = w;
    return .{ .arr = w, .owned = false };
}

const GdnStageDims = struct {
    num_k_heads: c_int,
    num_v_heads: c_int,
    dk: c_int,
    dv: c_int,
    key_dim: c_int,
    value_dim: c_int,
    conv_dim: c_int,
    kernel: c_int,
    batch: c_int,
    seq_len: c_int,
    is_prefill: bool,
    skip_output: bool,
};

const GdnProjected = struct {
    qkv: mlx.mlx_array = .{},
    z: mlx.mlx_array = .{},
    a: mlx.mlx_array = .{},
    b: mlx.mlx_array = .{},
    ab_packed: bool = false,

    fn deinit(self: *GdnProjected) void {
        if (self.qkv.ctx != null) _ = mlx.mlx_array_free(self.qkv);
        if (self.z.ctx != null) _ = mlx.mlx_array_free(self.z);
        if (self.a.ctx != null) _ = mlx.mlx_array_free(self.a);
        if (self.b.ctx != null) _ = mlx.mlx_array_free(self.b);
        self.* = .{};
    }
};

const GdnStagePrework = struct {
    q_scaled: mlx.mlx_array = .{},
    k_scaled: mlx.mlx_array = .{},
    v_heads: mlx.mlx_array = .{},
    g: mlx.mlx_array = .{},
    beta: mlx.mlx_array = .{},
    fused_prework: bool = false,

    fn deinit(self: *GdnStagePrework) void {
        if (self.q_scaled.ctx != null) _ = mlx.mlx_array_free(self.q_scaled);
        if (self.k_scaled.ctx != null) _ = mlx.mlx_array_free(self.k_scaled);
        if (self.v_heads.ctx != null) _ = mlx.mlx_array_free(self.v_heads);
        if (self.g.ctx != null) _ = mlx.mlx_array_free(self.g);
        if (self.beta.ctx != null) _ = mlx.mlx_array_free(self.beta);
        self.* = .{};
    }
};

const DirectSlot = struct { slot: u1, owner: mlx.mlx_array };

fn matchesRingTarget(owner: mlx.mlx_array, elems: usize, dtype: mlx.mlx_dtype) bool {
    if (!mlx.engine.isOurs(owner)) return false;
    if (mlx.mlx_array_dtype(owner) != dtype) return false;
    const sh = mlx.getShape(owner);
    return sh.len == 2 and sh[1] == 1 and sh[0] >= 0 and @as(usize, @intCast(sh[0])) >= elems;
}

/// Picks a sole, non-aliasing flat `[>= elems, 1]` ring buffer of `dtype` from `blocks` without
/// mutating `turn`. Returns `null` when the stream is not Cooler, no slot is sole (e.g. a
/// snapshot holds the spare slot), or every sole slot aliases `input` — caller falls back cleanly
/// to the existing copy-on-store path.
fn pickDirectRingSlot(
    blocks: *const [2]?mlx.mlx_array,
    turn: u1,
    input: mlx.mlx_array,
    elems: usize,
    dtype: mlx.mlx_dtype,
    _: mlx.mlx_stream,
) ?DirectSlot {
    const in_ours = input.ctx != null and mlx.engine.isOurs(input);
    const in_key: usize = if (in_ours) mlx.engine.storeKey(input) else 0;
    for ([2]u1{ turn, turn ^ 1 }) |idx| {
        const b = blocks[idx] orelse continue;
        if (!matchesRingTarget(b, elems, dtype)) continue;
        if (in_ours and mlx.engine.storeKey(b) == in_key) continue;
        if (!(mlx.engine.sole(b) catch false)) continue;
        return .{ .slot = idx, .owner = b };
    }
    return null;
}

/// Picks a single-slot sole ring buffer (`spec_conv_fixed` / `spec_state_fixed`) if it is sole,
/// covers `elems` of `dtype`, and does not alias any of `avoid`.
fn pickDirectSingleSlot(
    slot: ?mlx.mlx_array,
    avoid: []const mlx.mlx_array,
    elems: usize,
    dtype: mlx.mlx_dtype,
    _: mlx.mlx_stream,
) ?mlx.mlx_array {
    const b = slot orelse return null;
    if (!matchesRingTarget(b, elems, dtype)) return null;
    const b_key = mlx.engine.storeKey(b);
    for (avoid) |a| {
        if (a.ctx != null and mlx.engine.isOurs(a) and mlx.engine.storeKey(a) == b_key) return null;
    }
    if (!(mlx.engine.sole(b) catch false)) return null;
    return b;
}

fn commitConvState(ssm: *SSMCacheEntry, next: *mlx.mlx_array, direct: ?DirectSlot, s: mlx.mlx_stream) !void {
    if (direct) |d| {
        if (ssm.conv_state.ctx != null) _ = mlx.mlx_array_free(ssm.conv_state);
        ssm.conv_state = next.*;
        next.* = .{ .ctx = null };
        ssm.conv_turn = d.slot ^ 1;
        return;
    }
    try storeConvState(ssm, next, s);
}

fn commitSsmState(ssm: *SSMCacheEntry, next: *mlx.mlx_array, direct: ?DirectSlot, clear_replay: bool, s: mlx.mlx_stream) !void {
    if (direct) |d| {
        if (ssm.ssm_state.ctx != null) _ = mlx.mlx_array_free(ssm.ssm_state);
        ssm.ssm_state = next.*;
        next.* = .{ .ctx = null };
        if (clear_replay) ssm.spec_replay.deinit();
        ssm.ssm_turn = d.slot ^ 1;
        return;
    }
    try storeSsmState(ssm, next, clear_replay, s);
}

fn commitSpecConvInput(ssm: *SSMCacheEntry, next: *mlx.mlx_array, direct: ?mlx.mlx_array, s: mlx.mlx_stream) !void {
    if (direct != null) {
        if (ssm.spec_conv_input.ctx != null) _ = mlx.mlx_array_free(ssm.spec_conv_input);
        ssm.spec_conv_input = next.*;
        next.* = .{ .ctx = null };
        return;
    }
    try storeSpecConvInput(ssm, next, s);
}

fn commitSpecStateSeq(ssm: *SSMCacheEntry, next: *mlx.mlx_array, direct: ?mlx.mlx_array, s: mlx.mlx_stream) !void {
    if (direct != null) {
        if (ssm.spec_state_seq.ctx != null) _ = mlx.mlx_array_free(ssm.spec_state_seq);
        ssm.spec_state_seq = next.*;
        next.* = .{ .ctx = null };
        ssm.spec_replay.deinit();
        return;
    }
    try storeSpecStateSeq(ssm, next, s);
}

fn storeConvState(ssm: *SSMCacheEntry, next: *mlx.mlx_array, s: mlx.mlx_stream) !void {
    if (ssm.conv_fixed[0] == null and @import("../tensor/plan/plan_api.zig").arenaActive()) {
        @import("../tensor/core.zig").setRefusal("qwen4_gdn.storeConvState: conv_fixed missing during an active arena execution");
        return error.FixedBlocksHeld;
    }
    if (ssm.conv_state.ctx != null) _ = mlx.mlx_array_free(ssm.conv_state);
    ssm.conv_state = .{ .ctx = null };
    if (ssm.conv_fixed[0] != null) {
        ssm.conv_state = try fixed_ring.storeFixedPair(&ssm.conv_fixed, &ssm.conv_turn, next.*, @intCast(mlx.mlx_array_size(next.*)), s);
    } else {
        ssm.conv_state = next.*;
        next.* = .{ .ctx = null };
    }
}

fn storeSsmState(ssm: *SSMCacheEntry, next: *mlx.mlx_array, clear_replay: bool, s: mlx.mlx_stream) !void {
    if (ssm.ssm_fixed[0] == null and @import("../tensor/plan/plan_api.zig").arenaActive()) {
        @import("../tensor/core.zig").setRefusal("qwen4_gdn.storeSsmState: ssm_fixed missing during an active arena execution");
        return error.FixedBlocksHeld;
    }
    if (ssm.ssm_state.ctx != null) _ = mlx.mlx_array_free(ssm.ssm_state);
    ssm.ssm_state = .{ .ctx = null };
    if (clear_replay) ssm.spec_replay.deinit();
    if (ssm.ssm_fixed[0] != null) {
        ssm.ssm_state = try fixed_ring.storeFixedPair(&ssm.ssm_fixed, &ssm.ssm_turn, next.*, @intCast(mlx.mlx_array_size(next.*)), s);
    } else {
        ssm.ssm_state = next.*;
        next.* = .{ .ctx = null };
    }
}

fn storeSpecConvInput(ssm: *SSMCacheEntry, next: *mlx.mlx_array, s: mlx.mlx_stream) !void {
    if (ssm.spec_conv_fixed == null and @import("../tensor/plan/plan_api.zig").arenaActive()) {
        @import("../tensor/core.zig").setRefusal("qwen4_gdn.storeSpecConvInput: spec_conv_fixed missing during an active arena execution");
        return error.FixedBlocksHeld;
    }
    if (ssm.spec_conv_input.ctx != null) _ = mlx.mlx_array_free(ssm.spec_conv_input);
    ssm.spec_conv_input = .{ .ctx = null };
    if (ssm.spec_conv_fixed != null) {
        ssm.spec_conv_input = try fixed_ring.storeFixed(&ssm.spec_conv_fixed, next.*, @intCast(mlx.mlx_array_size(next.*)), s);
    } else {
        ssm.spec_conv_input = next.*;
        next.* = .{ .ctx = null };
    }
}

fn storeSpecStateSeq(ssm: *SSMCacheEntry, next: *mlx.mlx_array, s: mlx.mlx_stream) !void {
    if (ssm.spec_state_fixed == null and @import("../tensor/plan/plan_api.zig").arenaActive()) {
        @import("../tensor/core.zig").setRefusal("qwen4_gdn.storeSpecStateSeq: spec_state_fixed missing during an active arena execution");
        return error.FixedBlocksHeld;
    }
    if (ssm.spec_state_seq.ctx != null) _ = mlx.mlx_array_free(ssm.spec_state_seq);
    ssm.spec_state_seq = .{ .ctx = null };
    ssm.spec_replay.deinit();
    if (ssm.spec_state_fixed != null) {
        ssm.spec_state_seq = try fixed_ring.storeFixed(&ssm.spec_state_fixed, next.*, @intCast(mlx.mlx_array_size(next.*)), s);
    } else {
        ssm.spec_state_seq = next.*;
        next.* = .{ .ctx = null };
    }
}

fn holdSpecReplayDirect(ssm: *SSMCacheEntry, geo: gdn_decode.Geometry, inputs: gdn_decode.Inputs, packed_ab_view: mlx.mlx_array) !void {
    if (ssm.spec_state_seq.ctx != null) _ = mlx.mlx_array_free(ssm.spec_state_seq);
    ssm.spec_state_seq = .{ .ctx = null };
    ssm.spec_replay.deinit();
    var fixed_inputs = inputs;
    fixed_inputs.a = packed_ab_view;
    fixed_inputs.b = packed_ab_view;
    const pre_state = ssm.ssm_state;
    ssm.ssm_state = .{ .ctx = null };
    // Borrows `packed_ab_view`: `hold` array_sets its own reference, and the caller's `defer f.deinit()`
    // owns the single free on both success and error (no double-free on fault).
    try gdn_decode.replaySlot(&ssm.spec_replay).hold(pre_state, geo, fixed_inputs);
}

fn holdSpecReplay(ssm: *SSMCacheEntry, geo: gdn_decode.Geometry, inputs: gdn_decode.Inputs, ab_packed: bool, s: mlx.mlx_stream) !void {
    const has_ab_fixed = (ab_packed and ssm.spec_ab_fixed != null) or
        (!ab_packed and (ssm.spec_a_fixed != null or ssm.spec_ab_fixed != null) and ssm.spec_b_fixed != null);
    if (!has_ab_fixed and @import("../tensor/plan/plan_api.zig").arenaActive()) {
        @import("../tensor/core.zig").setRefusal("qwen4_gdn.holdSpecReplay: spec_a/b fixed ring missing during an active arena execution");
        return error.FixedBlocksHeld;
    }
    if (ssm.spec_state_seq.ctx != null) _ = mlx.mlx_array_free(ssm.spec_state_seq);
    ssm.spec_state_seq = .{ .ctx = null };
    ssm.spec_replay.deinit();
    if (ab_packed and ssm.spec_ab_fixed != null) {
        const ab_view = try fixed_ring.storeFixed(&ssm.spec_ab_fixed, inputs.a, @intCast(mlx.mlx_array_size(inputs.a)), s);
        defer _ = mlx.mlx_array_free(ab_view);
        var fixed_inputs = inputs;
        fixed_inputs.a = ab_view;
        fixed_inputs.b = ab_view;
        const pre_state = ssm.ssm_state;
        ssm.ssm_state = .{ .ctx = null };
        try gdn_decode.replaySlot(&ssm.spec_replay).hold(pre_state, geo, fixed_inputs);
    } else if (!ab_packed and (ssm.spec_a_fixed != null or ssm.spec_ab_fixed != null) and ssm.spec_b_fixed != null) {
        const a_slot = if (ssm.spec_a_fixed != null) &ssm.spec_a_fixed else &ssm.spec_ab_fixed;
        const a_view = try fixed_ring.storeFixed(a_slot, inputs.a, @intCast(mlx.mlx_array_size(inputs.a)), s);
        defer _ = mlx.mlx_array_free(a_view);
        const b_view = try fixed_ring.storeFixed(&ssm.spec_b_fixed, inputs.b, @intCast(mlx.mlx_array_size(inputs.b)), s);
        defer _ = mlx.mlx_array_free(b_view);
        var fixed_inputs = inputs;
        fixed_inputs.a = a_view;
        fixed_inputs.b = b_view;
        const pre_state = ssm.ssm_state;
        ssm.ssm_state = .{ .ctx = null };
        try gdn_decode.replaySlot(&ssm.spec_replay).hold(pre_state, geo, fixed_inputs);
    } else {
        const pre_state = ssm.ssm_state;
        ssm.ssm_state = .{ .ctx = null };
        try gdn_decode.replaySlot(&ssm.spec_replay).hold(pre_state, geo, inputs);
    }
}

/// Stage 1: Resolve or compute GDN input projections (`qkv`, `z`, `a`, `b`), taking ownership of
/// caller-supplied `projected` slices when present.
fn projectGdnInputs(
    self: *Trunk,
    x: mlx.mlx_array,
    la: *const LinearAttnWeights,
    dims: GdnStageDims,
    projected: ?GdnVerifyInputs,
    lora: ?*const qwen4_common.LayerLoraGpu,
) !GdnProjected {
    var out: GdnProjected = .{};
    errdefer out.deinit();
    if (projected) |values| {
        out.qkv = values.qkv;
        out.z = values.z;
        out.a = values.a;
        out.b = values.b;
        out.ab_packed = la.ab != .absent and mlx.getShape(out.a)[2] == 2 * dims.num_v_heads;
    } else if (dims.batch > 0 and dims.seq_len > 0 and
        @as(usize, @intCast(dims.batch)) * @as(usize, @intCast(dims.seq_len)) >= @min(affine_int8.MIN_M, @min(fp8_int8.shared().block_min_m, fp8_int8.shared().mxfp8_min_m)))
    {
        if (la.ab != .absent) {
            var outs3: [3]mlx.mlx_array = undefined;
            try self.qmatmulShared(x, &.{ &la.qkv, &la.z, &la.ab }, &outs3);
            out.qkv = outs3[0];
            out.z = outs3[1];
            out.a = outs3[2];
            out.b = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&out.b, out.a));
            out.ab_packed = true;
        } else {
            var outs4: [4]mlx.mlx_array = undefined;
            try self.qmatmulShared(x, &.{ &la.qkv, &la.z, &la.a, &la.b }, &outs4);
            out.qkv = outs4[0];
            out.z = outs4[1];
            out.a = outs4[2];
            out.b = outs4[3];
        }
    } else if (dims.batch == 1 and dims.seq_len == 1 and la.qkvzab != .absent and trunk_mod.shared().linear_tap == null) {
        const all = try self.qmatmul(x, &la.qkvzab);
        defer _ = mlx.mlx_array_free(all);
        const qkv_end = la.qkv_rows;
        const z_end = qkv_end + la.z_rows;
        const ab_end = z_end + la.ab_rows;
        out.qkv = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(&out.qkv, all, &.{ 0, 0, 0 }, 3, &.{ 1, 1, qkv_end }, 3, &.{ 1, 1, 1 }, 3, self.s));
        out.z = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(&out.z, all, &.{ 0, 0, qkv_end }, 3, &.{ 1, 1, z_end }, 3, &.{ 1, 1, 1 }, 3, self.s));
        out.a = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_slice(&out.a, all, &.{ 0, 0, z_end }, 3, &.{ 1, 1, ab_end }, 3, &.{ 1, 1, 1 }, 3, self.s));
        out.b = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&out.b, out.a));
        out.ab_packed = true;
    } else {
        const proj = try gdnProjGpu(self, x, la);
        out.qkv = proj.qkv;
        out.z = proj.z;
        if (la.ab != .absent) {
            out.a = try self.qmatmul(x, &la.ab);
            out.b = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&out.b, out.a));
            out.ab_packed = true;
        } else {
            out.a = try self.qmatmul(x, &la.a);
            out.b = try self.qmatmul(x, &la.b);
        }
    }
    // Apply stacked GDN input LoRAs (`qkv + z + a + b` via ONE `loraDown` on `x`) when unprojected.
    if (projected == null) if (lora) |l| if (l.hasGdnIn()) {
        if (out.ab_packed and (l.gdn_a.present() or l.gdn_b.present())) {
            const sh = mlx.getShape(out.a);
            const hv: c_int = dims.num_v_heads;
            var a_only = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(a_only);
            try mlx.check(mlx.mlx_slice(&a_only, out.a, &.{ 0, 0, 0 }, 3, &.{ sh[0], sh[1], hv }, 3, &.{ 1, 1, 1 }, 3, self.s));
            var b_only = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(b_only);
            try mlx.check(mlx.mlx_slice(&b_only, out.a, &.{ 0, 0, hv }, 3, &.{ sh[0], sh[1], 2 * hv }, 3, &.{ 1, 1, 1 }, 3, self.s));
            _ = mlx.mlx_array_free(out.a);
            _ = mlx.mlx_array_free(out.b);
            out.a = a_only;
            out.b = b_only;
            out.ab_packed = false;
        }
        const mid = try qwen4_common.computeStackedMid(self.s, x, l.gdn_in_a_t);
        defer _ = mlx.mlx_array_free(mid);
        try qwen4_common.applyStackedMidUpInto(self.s, &out.qkv, mid, l.gdn_qkv);
        try qwen4_common.applyStackedMidUpInto(self.s, &out.z, mid, l.gdn_z);
        try qwen4_common.applyStackedMidUpInto(self.s, &out.a, mid, l.gdn_a);
        try qwen4_common.applyStackedMidUpInto(self.s, &out.b, mid, l.gdn_b);
    };
    return out;
}

fn applyGdnOutProj(self: *Trunk, flat: mlx.mlx_array, la: *const LinearAttnWeights, lora: ?*const qwen4_common.LayerLoraGpu) !mlx.mlx_array {
    var y = try self.qmatmul(flat, &la.out);
    errdefer _ = mlx.mlx_array_free(y);
    if (lora) |l| if (l.gdn_out.present()) {
        try qwen4_common.applyStandaloneLoraInto(self.s, &y, flat, l.gdn_out);
    };
    return y;
}

/// Stage 2: Fused decode/verify recurrence fast path (mlx-serve #517 port). Returns `null` when
/// geometry or runtime switches decline to the general prework + recurrence chain.
fn tryGdnDecodeRecur(
    self: *Trunk,
    la: *const LinearAttnWeights,
    ssm: *SSMCacheEntry,
    dims: GdnStageDims,
    proj: *const GdnProjected,
    inv_scale_sq: mlx.mlx_array,
    inv_sqrt_sc: mlx.mlx_array,
    lora: ?*const qwen4_common.LayerLoraGpu,
) !?mlx.mlx_array {
    const cfg = &self.config;
    const capture = self.spec_capture_ssm and dims.seq_len >= 2;
    const batch_ok = if (capture) dims.batch == 1 else (dims.seq_len == 1 and dims.batch >= 1 and dims.batch <= gdn_decode.recurMaxBatch());
    if (!(batch_ok and dims.kernel == 4 and ssm.initialized and ssm.conv_state.ctx != null and
        ssm.ssm_state.ctx != null and (if (capture) dims.seq_len >= 2 else dims.seq_len == 1) and
        !cfg.kda_vector_gate and !qwen4Standin().gdn_recur and
        !diagEnvOnCached(&gdn_check_env, "QWEN4_GDN_CHECK") and gdnDecodeRecurEnabled()))
    {
        return null;
    }
    const geo = gdn_decode.Geometry{ .hk = dims.num_k_heads, .hv = dims.num_v_heads, .dk = dims.dk, .dv = dims.dv };
    const inputs = gdn_decode.Inputs{
        .qkv = proj.qkv,
        .a = proj.a,
        .b = proj.b,
        .conv_state = ssm.conv_state,
        .ssm_state = ssm.ssm_state,
        .conv_w = la.conv1d_w,
        .A_log = la.A_log,
        .dt_bias = la.dt_bias,
        .q_scale = inv_scale_sq,
        .k_scale = inv_sqrt_sc,
        .gate_dtype = cfg.gdnGateDtype(),
    };
    const eps_ref = try getGdnEps(self);
    defer if (eps_ref.owned) {
        _ = mlx.mlx_array_free(eps_ref.arr);
    };
    const eps = eps_ref.arr;
    const batched_decode = dims.batch > 1 and dims.seq_len == 1 and !capture;
    const conv_elems: usize = @as(usize, @intCast(dims.batch)) * 3 * @as(usize, @intCast(dims.conv_dim));
    const ssm_elems: usize = @as(usize, @intCast(dims.batch)) * @as(usize, @intCast(dims.num_v_heads)) * @as(usize, @intCast(dims.dv)) * @as(usize, @intCast(dims.dk));
    const ssm_dtype = mlx.mlx_array_dtype(inputs.ssm_state);
    const direct_conv = if (batched_decode) null else pickDirectRingSlot(&ssm.conv_fixed, ssm.conv_turn, inputs.conv_state, conv_elems, .bfloat16, self.s);
    const direct_ssm = if (batched_decode) null else pickDirectRingSlot(&ssm.ssm_fixed, ssm.ssm_turn, inputs.ssm_state, ssm_elems, ssm_dtype, self.s);

    if (capture and gdnVerifyFoldFor(dims.seq_len)) {
        const ci_elems: usize = @as(usize, @intCast(3 + dims.seq_len)) * @as(usize, @intCast(dims.conv_dim));
        const seq_elems: usize = @as(usize, @intCast(dims.seq_len - 1)) * ssm_elems;
        const direct_ci = pickDirectSingleSlot(ssm.spec_conv_fixed, &.{ inputs.conv_state, inputs.qkv }, ci_elems, .bfloat16, self.s);
        const direct_seq = pickDirectSingleSlot(ssm.spec_state_fixed, &.{inputs.ssm_state}, seq_elems, ssm_dtype, self.s);
        const dsts = gdn_decode.DirectDsts{
            .conv_out = if (direct_conv) |d| d.owner else null,
            .ssm_out = if (direct_ssm) |d| d.owner else null,
            .conv_in = direct_ci,
            .state_seq = direct_seq,
        };
        if (try gdn_decode.stepFoldInto(geo, dims.seq_len, inputs, proj.z, la.norm_w, eps, !cfg.kda_sigmoid_out_gate, dsts, self.s)) |result| {
            var f = result;
            defer f.deinit();
            try commitSpecConvInput(ssm, &f.conv_input, direct_ci, self.s);
            try commitSpecStateSeq(ssm, &f.state_seq, direct_seq, self.s);
            try commitConvState(ssm, &f.conv_state, direct_conv, self.s);
            try commitSsmState(ssm, &f.ssm_state, direct_ssm, false, self.s);
            gdn_verify_recur_engaged = true;
            if (!gdn_verify_fold_engaged) {
                gdn_verify_fold_engaged = true;
                log.info("[gdn] verify fold engaged: S={d} Hk={d} Hv={d}\n", .{ dims.seq_len, dims.num_k_heads, dims.num_v_heads });
            }
            return if (dims.skip_output) try standinRef(f.gated) else try applyGdnOutProj(self, f.gated, la, lora);
        }
    }
    if (!batched_decode and dims.seq_len == 1 and !capture and gdnDecodeFusedEnabled()) {
        const dsts = gdn_decode.DirectDsts{
            .conv_out = if (direct_conv) |d| d.owner else null,
            .ssm_out = if (direct_ssm) |d| d.owner else null,
        };
        if (try gdn_decode.stepFoldDecodeInto(geo, inputs, proj.z, la.norm_w, eps, !cfg.kda_sigmoid_out_gate, dsts, self.s)) |result| {
            var f = result;
            defer f.deinit();
            try commitConvState(ssm, &f.conv_state, direct_conv, self.s);
            try commitSsmState(ssm, &f.ssm_state, direct_ssm, true, self.s);
            if (!gdn_decode_recur_engaged) {
                gdn_decode_recur_engaged = true;
                log.info("[gdn] decode fold engaged: Hk={d} Hv={d}\n", .{ dims.num_k_heads, dims.num_v_heads });
            }
            return if (dims.skip_output) try standinRef(f.gated) else try applyGdnOutProj(self, f.gated, la, lora);
        }
    }
    if (capture and dims.seq_len >= 2 and gdnDecodeFusedEnabled()) {
        const ci_elems: usize = @as(usize, @intCast(3 + dims.seq_len)) * @as(usize, @intCast(dims.conv_dim));
        const direct_ci = pickDirectSingleSlot(ssm.spec_conv_fixed, &.{ inputs.conv_state, inputs.qkv }, ci_elems, .bfloat16, self.s);
        // The nocap kernel stashes the packed a/b verbatim into `ab_out` this dispatch, so
        // spec-replay capture views the ring directly instead of a per-layer copy_into.
        // No slot / not packed / aliasing a live input -> null here, and holdSpecReplay's
        // storeFixed below keeps the exact fallback.
        const direct_ab = if (proj.ab_packed)
            pickDirectSingleSlot(ssm.spec_ab_fixed, &.{ inputs.a, inputs.b }, @as(usize, @intCast(dims.seq_len)) * 2 * @as(usize, @intCast(dims.num_v_heads)), .bfloat16, self.s)
        else
            null;
        const dsts = gdn_decode.DirectDsts{
            .conv_out = if (direct_conv) |d| d.owner else null,
            .ssm_out = if (direct_ssm) |d| d.owner else null,
            .conv_in = direct_ci,
            .ab_out = direct_ab,
        };
        if (try gdn_decode.stepFoldNocapInto(geo, dims.seq_len, inputs, proj.z, la.norm_w, eps, !cfg.kda_sigmoid_out_gate, dsts, self.s)) |result| {
            var f = result;
            defer f.deinit();
            try commitSpecConvInput(ssm, &f.conv_input, direct_ci, self.s);
            if (direct_ab != null and f.ab_out.ctx != null) {
                // `hold` array_sets the view, and `defer f.deinit()` frees our handle on both
                // success and error; the kernel write is already queued ahead of any replay read.
                try holdSpecReplayDirect(ssm, geo, inputs, f.ab_out);
            } else {
                try holdSpecReplay(ssm, geo, inputs, proj.ab_packed, self.s);
            }
            try commitConvState(ssm, &f.conv_state, direct_conv, self.s);
            try commitSsmState(ssm, &f.ssm_state, direct_ssm, false, self.s);
            gdn_verify_recur_engaged = true;
            if (!gdn_verify_nocap_fold_engaged) {
                gdn_verify_nocap_fold_engaged = true;
                log.info("[gdn] verify nocap fold engaged: S={d} Hk={d} Hv={d}\n", .{ dims.seq_len, dims.num_k_heads, dims.num_v_heads });
            }
            return if (dims.skip_output) try standinRef(f.gated) else try applyGdnOutProj(self, f.gated, la, lora);
        }
    }
    const step_dsts = gdn_decode.DirectDsts{
        .conv_out = if (direct_conv) |d| d.owner else null,
        .ssm_out = if (direct_ssm) |d| d.owner else null,
    };
    var r = (try gdn_decode.stepInto(geo, dims.seq_len, inputs, false, step_dsts, self.s)) orelse return null;
    defer r.deinit();
    const flat = (try gdnNormGateFused(self.s, r.y, proj.z, 0, dims.value_dim, la.norm_w, eps, !cfg.kda_sigmoid_out_gate, dims.num_v_heads, dims.dv, dims.batch, dims.seq_len)) orelse return null;
    defer _ = mlx.mlx_array_free(flat);
    if (capture) {
        // Rollback slices the conv INPUT, as the chain stashes it.
        var conv_input = blk: {
            var made = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(made);
            const arr = [_]mlx.mlx_array{ ssm.conv_state, proj.qkv };
            const vec = mlx.mlx_vector_array_new_data(&arr, 2);
            defer _ = mlx.mlx_vector_array_free(vec);
            try mlx.check(mlx.mlx_concatenate_axis(&made, vec, 1, self.s));
            break :blk made;
        };
        defer if (conv_input.ctx != null) {
            _ = mlx.mlx_array_free(conv_input);
        };
        try storeSpecConvInput(ssm, &conv_input, self.s);
        try holdSpecReplay(ssm, geo, inputs, proj.ab_packed, self.s);
    }
    try commitConvState(ssm, &r.conv_state, direct_conv, self.s);
    try commitSsmState(ssm, &r.ssm_state, direct_ssm, !capture, self.s);
    if (batched_decode) {
        if (!gdn_decode_recur_engaged) {
            gdn_decode_recur_engaged = true;
            log.info("[gdn] decode recur engaged: S=1 Hk={d} Hv={d} B={d}\n", .{ dims.num_k_heads, dims.num_v_heads, dims.batch });
        }
        return if (dims.skip_output) try standinRef(flat) else try applyGdnOutProj(self, flat, la, lora);
    }
    const once = if (dims.seq_len == 1) &gdn_decode_recur_engaged else &gdn_verify_recur_engaged;
    if (!once.*) {
        once.* = true;
        log.info("[gdn] {s} recur engaged: S={d} Hk={d} Hv={d}\n", .{ if (dims.seq_len == 1) "decode" else "verify", dims.seq_len, dims.num_k_heads, dims.num_v_heads });
    }
    return if (dims.skip_output) try standinRef(flat) else try applyGdnOutProj(self, flat, la, lora);
}

/// Stage 3: Conv1d + Q/K RMS norm + gate/beta prework (fused kernel or composed chain).
fn runGdnPrework(
    self: *Trunk,
    la: *const LinearAttnWeights,
    ssm: *SSMCacheEntry,
    layer_idx: usize,
    dims: GdnStageDims,
    proj: *const GdnProjected,
    inv_scale_sq: mlx.mlx_array,
    inv_sqrt_sc: mlx.mlx_array,
) !GdnStagePrework {
    const cfg = &self.config;
    var out: GdnStagePrework = .{};
    errdefer out.deinit();
    var g_fused: ?mlx.mlx_array = null;
    var beta_fused: ?mlx.mlx_array = null;
    errdefer if (g_fused) |arr| {
        _ = mlx.mlx_array_free(arr);
    };
    errdefer if (beta_fused) |arr| {
        _ = mlx.mlx_array_free(arr);
    };

    // Wide prework is token-local; a cold chunk supplies the same zero history as conv1dWithCache.
    const prefill_fused = cfg.longCtxGated() and dims.is_prefill and gdnPrefillFusedFor(dims.seq_len, dims.batch);
    if (!cfg.kda_vector_gate and
        (dims.batch * dims.seq_len <= GDN_FUSED_MAX_ROWS or prefill_fused) and
        dims.kernel == 4 and (ssm.initialized or prefill_fused))
    blk: {
        var zero_conv = mlx.mlx_array{ .ctx = null };
        defer if (zero_conv.ctx != null) {
            _ = mlx.mlx_array_free(zero_conv);
        };
        const cold = !ssm.initialized;
        const shared_zero = if (cold and dims.batch == 1) qwen4_state.ofConst(self).gdn_zero_conv else null;
        if (cold and shared_zero == null) {
            zero_conv = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_zeros(&zero_conv, &[_]c_int{ dims.batch, 3, dims.conv_dim }, 3, .bfloat16, self.s));
        }
        const incoming_conv = if (!cold) ssm.conv_state else (shared_zero orelse zero_conv);
        const conv_elems: usize = @as(usize, @intCast(dims.batch)) * 3 * @as(usize, @intCast(dims.conv_dim));
        const direct_conv = pickDirectRingSlot(&ssm.conv_fixed, ssm.conv_turn, incoming_conv, conv_elems, .bfloat16, self.s);
        var pre = (try gdnPreworkFused(self.s, .{
            .qkv = proj.qkv,
            .qkv_off = 0,
            .qkv_stride = dims.conv_dim,
            .b = proj.b,
            .b_off = if (proj.ab_packed) dims.num_v_heads else 0,
            .b_stride = if (proj.ab_packed) 2 * dims.num_v_heads else dims.num_v_heads,
            .a = proj.a,
            .a_off = 0,
            .a_stride = if (proj.ab_packed) 2 * dims.num_v_heads else dims.num_v_heads,
            .A_log = la.A_log,
            .dt_bias = la.dt_bias,
            .conv_state = incoming_conv,
            .conv_w = la.conv1d_w,
            .q_scale = inv_scale_sq,
            .k_scale = inv_sqrt_sc,
            .hk = dims.num_k_heads,
            .hv = dims.num_v_heads,
            .dk = dims.dk,
            .dv = dims.dv,
            .seq = dims.seq_len,
            .batch = dims.batch,
            .gate_dtype = cfg.gdnGateDtype(),
            .direct_conv_out = if (direct_conv) |d| d.owner else null,
        })) orelse break :blk;
        errdefer {
            if (pre.q.ctx != null) _ = mlx.mlx_array_free(pre.q);
            if (pre.k.ctx != null) _ = mlx.mlx_array_free(pre.k);
            if (pre.v.ctx != null) _ = mlx.mlx_array_free(pre.v);
            if (pre.conv_state.ctx != null) _ = mlx.mlx_array_free(pre.conv_state);
            if (pre.g.ctx != null) _ = mlx.mlx_array_free(pre.g);
            if (pre.beta.ctx != null) _ = mlx.mlx_array_free(pre.beta);
        }
        // Spec-capture rollback slices the conv INPUT; build the concat
        // the composed path would have stashed (lazy, one launch).
        if (self.spec_capture_ssm) {
            const arr = [_]mlx.mlx_array{ incoming_conv, proj.qkv };
            const vec = mlx.mlx_vector_array_new_data(&arr, 2);
            defer _ = mlx.mlx_vector_array_free(vec);
            var conv_input = mlx.mlx_array_new();
            defer if (conv_input.ctx != null) {
                _ = mlx.mlx_array_free(conv_input);
            };
            try mlx.check(mlx.mlx_concatenate_axis(&conv_input, vec, 1, self.s));
            try storeSpecConvInput(ssm, &conv_input, self.s);
        }
        if (diagEnvOnCached(&gdn_check_env, "QWEN4_GDN_CHECK")) {
            var ck_a: mlx.mlx_array = .{};
            var ck_b: mlx.mlx_array = .{};
            defer if (ck_a.ctx != null) {
                _ = mlx.mlx_array_free(ck_a);
            };
            defer if (ck_b.ctx != null) {
                _ = mlx.mlx_array_free(ck_b);
            };
            if (proj.ab_packed) {
                const strides3 = [_]c_int{ 1, 1, 1 };
                ck_a = mlx.mlx_array_new();
                ck_b = mlx.mlx_array_new();
                mlx.check(mlx.mlx_slice(&ck_a, proj.a, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ dims.batch, dims.seq_len, dims.num_v_heads }, 3, &strides3, 3, self.s)) catch {};
                mlx.check(mlx.mlx_slice(&ck_b, proj.b, &[_]c_int{ 0, 0, dims.num_v_heads }, 3, &[_]c_int{ dims.batch, dims.seq_len, 2 * dims.num_v_heads }, 3, &strides3, 3, self.s)) catch {};
            }
            gdnCheckFused(self, la, proj.qkv, incoming_conv, if (ck_b.ctx != null) ck_b else proj.b, if (ck_a.ctx != null) ck_a else proj.a, &pre, layer_idx, dims.num_k_heads, dims.num_v_heads, dims.dk, dims.dv, dims.batch, dims.seq_len) catch |e| log.warn("[gdn-check] failed: {s}\n", .{@errorName(e)});
        }
        try commitConvState(ssm, &pre.conv_state, direct_conv, self.s);
        if (pre.conv_state.ctx != null) {
            _ = mlx.mlx_array_free(pre.conv_state);
            pre.conv_state = .{ .ctx = null };
        }
        ssm.initialized = true;
        if (prefill_fused and dims.seq_len >= 512 and !gdn_prefill_engaged) {
            gdn_prefill_engaged = true;
            log.info("[gdn-prefill] engaged: S={d} B={d} cold={}\n", .{ dims.seq_len, dims.batch, cold });
        }
        out.q_scaled = pre.q;
        pre.q = .{ .ctx = null };
        out.k_scaled = pre.k;
        pre.k = .{ .ctx = null };
        out.v_heads = pre.v;
        pre.v = .{ .ctx = null };
        out.fused_prework = true;
        if (gdnDecodeFusedEnabled()) {
            g_fused = pre.g;
            pre.g = .{ .ctx = null };
            beta_fused = pre.beta;
            pre.beta = .{ .ctx = null };
        } else {
            _ = mlx.mlx_array_free(pre.g);
            pre.g = .{ .ctx = null };
            _ = mlx.mlx_array_free(pre.beta);
            pre.beta = .{ .ctx = null };
        }
    }

    if (!out.fused_prework) {
        const conv_out = try conv1dWithCache(self, proj.qkv, la.conv1d_w, null, ssm, dims.batch, dims.conv_dim, dims.kernel, true);
        defer _ = mlx.mlx_array_free(conv_out);

        const strides3 = [_]c_int{ 1, 1, 1 };
        var q_flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_flat);
        {
            const start = [_]c_int{ 0, 0, 0 };
            const stop = [_]c_int{ dims.batch, dims.seq_len, dims.key_dim };
            try mlx.check(mlx.mlx_slice(&q_flat, conv_out, &start, 3, &stop, 3, &strides3, 3, self.s));
        }
        var k_flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_flat);
        {
            const start = [_]c_int{ 0, 0, dims.key_dim };
            const stop = [_]c_int{ dims.batch, dims.seq_len, dims.key_dim * 2 };
            try mlx.check(mlx.mlx_slice(&k_flat, conv_out, &start, 3, &stop, 3, &strides3, 3, self.s));
        }
        var v_flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(v_flat);
        {
            const start = [_]c_int{ 0, 0, dims.key_dim * 2 };
            const stop = [_]c_int{ dims.batch, dims.seq_len, dims.key_dim * 2 + dims.value_dim };
            try mlx.check(mlx.mlx_slice(&v_flat, conv_out, &start, 3, &stop, 3, &strides3, 3, self.s));
        }

        const q_shape = [_]c_int{ dims.batch, dims.seq_len, dims.num_k_heads, dims.dk };
        const k_shape = [_]c_int{ dims.batch, dims.seq_len, dims.num_k_heads, dims.dk };
        const v_shape = [_]c_int{ dims.batch, dims.seq_len, dims.num_v_heads, dims.dv };
        var q_heads = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_heads);
        var k_heads = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_heads);
        try mlx.check(mlx.mlx_reshape(&q_heads, q_flat, &q_shape, 4, self.s));
        try mlx.check(mlx.mlx_reshape(&k_heads, k_flat, &k_shape, 4, self.s));
        out.v_heads = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_reshape(&out.v_heads, v_flat, &v_shape, 4, self.s));

        const ones_w_ref = try getGdnOnesW(self, dims.dk);
        defer if (ones_w_ref.owned) {
            _ = mlx.mlx_array_free(ones_w_ref.arr);
        };
        const ones_w = ones_w_ref.arr;

        var q_norm = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(q_norm);
        try mlx.check(mlx.mlx_fast_rms_norm(&q_norm, q_heads, ones_w, 1e-6, self.s));
        out.q_scaled = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_multiply(&out.q_scaled, q_norm, inv_scale_sq, self.s));

        var k_norm = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(k_norm);
        try mlx.check(mlx.mlx_fast_rms_norm(&k_norm, k_heads, ones_w, 1e-6, self.s));
        out.k_scaled = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_multiply(&out.k_scaled, k_norm, inv_sqrt_sc, self.s));
    }

    var a_unpacked: mlx.mlx_array = .{};
    defer if (a_unpacked.ctx != null) {
        _ = mlx.mlx_array_free(a_unpacked);
    };
    var b_unpacked: mlx.mlx_array = .{};
    defer if (b_unpacked.ctx != null) {
        _ = mlx.mlx_array_free(b_unpacked);
    };
    if (proj.ab_packed and (g_fused == null or beta_fused == null)) {
        const strides3 = [_]c_int{ 1, 1, 1 };
        if (g_fused == null) {
            a_unpacked = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&a_unpacked, proj.a, &[_]c_int{ 0, 0, 0 }, 3, &[_]c_int{ dims.batch, dims.seq_len, dims.num_v_heads }, 3, &strides3, 3, self.s));
        }
        if (beta_fused == null) {
            b_unpacked = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_slice(&b_unpacked, proj.b, &[_]c_int{ 0, 0, dims.num_v_heads }, 3, &[_]c_int{ dims.batch, dims.seq_len, 2 * dims.num_v_heads }, 3, &strides3, 3, self.s));
        }
    }
    if (g_fused) |gf| {
        out.g = gf;
        g_fused = null;
    } else {
        out.g = try computeGdnGate(self, la.A_log, if (a_unpacked.ctx != null) a_unpacked else proj.a, la.dt_bias);
    }
    if (beta_fused) |bf| {
        out.beta = bf;
        beta_fused = null;
    } else {
        var bt = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(bt);
        try mlx.check(mlx.mlx_sigmoid(&bt, if (b_unpacked.ctx != null) b_unpacked else proj.b, self.s));
        out.beta = bt;
    }
    return out;
}

const GdnRecurCfgKey = struct {
    batch: c_int,
    seq_len: c_int,
    dk: c_int,
    dv: c_int,
    hk: c_int,
    hv: c_int,
    in_dt: mlx.mlx_dtype,
    st_dt: mlx.mlx_dtype,
    route: GdnRoute,
    spec_capture: bool,
};
var gdn_recur_cfgs = QsaCfgCache(GdnRecurCfgKey, 1){};
var gdn_seq_scalars: @import("sushi_trellis").side_cache.SideCache(c_int, 8) = .{};

const CachedScalar = struct {
    arr: mlx.mlx_array,
    owned: bool,
};

fn getGdnIntScalar(s: mlx.mlx_stream, v: c_int) !CachedScalar {
    const side: u1 = 1;
    if (gdn_seq_scalars.get(side, v)) |arr| return .{ .arr = arr, .owned = false };
    const scope = mlx.engine.enter(s);
    defer scope.end();
    if (mlx.engine.planActive()) return .{ .arr = try mlx.newInt(v), .owned = true };
    const arr = try gdn_seq_scalars.put(side, v, mlx.mlx_array_new_int(v));
    return .{ .arr = arr, .owned = false };
}

fn getGdnRecurCfg(key: GdnRecurCfgKey) !mlx.mlx_fast_metal_kernel_config {
    if (gdn_recur_cfgs.get(key)) |hit| return hit[0];
    const config = mlx.mlx_fast_metal_kernel_config_new();
    errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
    const y_shape = [_]c_int{ key.batch, key.seq_len, key.hv, key.dv };
    const state_shape = [_]c_int{ key.batch, key.hv, key.dv, key.dk };
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &y_shape, 4, .bfloat16));
    if (key.spec_capture) {
        // Capture-tail trim (`proof/ssm-gdn/SsmRollback.lean`: `stock_trim`, `trimmed_saving`):
        // kernel writes only `t + 1 < T`, so allocate `T - 1` rows instead of `T`.
        std.debug.assert(key.seq_len >= 2);
        const state_seq_shape = [_]c_int{ key.seq_len - 1, key.batch, key.hv, key.dv, key.dk };
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &state_seq_shape, 5, key.st_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &state_shape, 4, key.st_dt));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, 32, key.dv, key.batch * key.hv));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, 32, 4, 1));
    } else {
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, &state_shape, 4, key.st_dt));
        try gdnSetGrid(config, key.route, key.dv, key.hv, key.batch);
    }
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "InT", key.in_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "StT", key.st_dt));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "OutT", .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "Dk", key.dk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "Dv", key.dv));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "Hk", key.hk));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_int(config, "Hv", key.hv));
    gdn_recur_cfgs.put(key, .{config});
    return config;
}

/// Stage 4: Initialize recurrent state when cold and dispatch either the spec-capture sequence
/// kernel or the normal/prefill blocked recurrence kernel.
fn runGdnRecurrence(
    self: *Trunk,
    ssm: *SSMCacheEntry,
    dims: GdnStageDims,
    pre: *const GdnStagePrework,
    state_dtype: mlx.mlx_dtype,
) !mlx.mlx_array {
    const cfg = &self.config;
    const vector_gate = cfg.kda_vector_gate;
    // Check `ssm_state.ctx == null`, not `ssm.initialized` (`conv1dWithCache` already set it).
    if (ssm.ssm_state.ctx == null) {
        if (dims.batch == 1 and qwen4_state.ofConst(self).gdn_zero_state != null) {
            try mlx.check(mlx.mlx_array_set(&ssm.ssm_state, qwen4_state.ofConst(self).gdn_zero_state.?));
        } else {
            const state_shape = [_]c_int{ dims.batch, dims.num_v_heads, dims.dv, dims.dk };
            ssm.ssm_state = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_zeros(&ssm.ssm_state, &state_shape, 4, state_dtype, self.s));
        }
        if (state_dtype == .float32 and !gdn_state_f32_logged) {
            gdn_state_f32_logged = true;
            log.info("[gdn] recurrent state f32\n", .{});
        }
    }

    const t_sc = try getGdnIntScalar(self.s, dims.seq_len);
    defer if (t_sc.owned) {
        _ = mlx.mlx_array_free(t_sc.arr);
    };
    const T_scalar = t_sc.arr;

    const y_shape = [_]c_int{ dims.batch, dims.seq_len, dims.num_v_heads, dims.dv };
    const gdn_in_dtype = mlx.mlx_array_dtype(pre.q_scaled);
    const gdn_in_itemsize = mlx.mlx_array_itemsize(pre.q_scaled);
    const gdn_state_dtype = mlx.mlx_array_dtype(ssm.ssm_state);

    var y_bthd = mlx.mlx_array_new();
    errdefer if (y_bthd.ctx != null) {
        _ = mlx.mlx_array_free(y_bthd);
    };

    if (self.spec_capture_ssm and dims.seq_len >= 2) {
        const config = try getGdnRecurCfg(.{
            .batch = dims.batch,
            .seq_len = dims.seq_len,
            .dk = dims.dk,
            .dv = dims.dv,
            .hk = dims.num_k_heads,
            .hv = dims.num_v_heads,
            .in_dt = gdn_in_dtype,
            .st_dt = gdn_state_dtype,
            .route = .stock,
            .spec_capture = true,
        });

        const seq_stride_sc = try getGdnIntScalar(self.s, dims.batch * dims.num_v_heads * dims.dv * dims.dk);
        defer if (seq_stride_sc.owned) {
            _ = mlx.mlx_array_free(seq_stride_sc.arr);
        };
        const inputs_arr = [_]mlx.mlx_array{ pre.q_scaled, pre.k_scaled, pre.v_heads, pre.g, pre.beta, ssm.ssm_state, T_scalar, seq_stride_sc.arr };
        const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
        defer _ = mlx.mlx_vector_array_free(inputs_vec);

        const gdn_kernel = try getGdnKernelSeq(vector_gate);
        var outputs_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(outputs_vec);
        {
            const rep = rep_stage.enter(.gdn);
            defer rep.end();
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, gdn_kernel, inputs_vec, config, self.s));
        }
        if (mlx.mlx_vector_array_size(outputs_vec) != 3) return error.MetalKernelBadOutputCount;
        try mlx.check(mlx.mlx_vector_array_get(&y_bthd, outputs_vec, 0));

        var state_seq = mlx.mlx_array_new();
        defer if (state_seq.ctx != null) {
            _ = mlx.mlx_array_free(state_seq);
        };
        try mlx.check(mlx.mlx_vector_array_get(&state_seq, outputs_vec, 1));
        try storeSpecStateSeq(ssm, &state_seq, self.s);

        var final_state = mlx.mlx_array_new();
        defer if (final_state.ctx != null) {
            _ = mlx.mlx_array_free(final_state);
        };
        try mlx.check(mlx.mlx_vector_array_get(&final_state, outputs_vec, 2));
        try storeSsmState(ssm, &final_state, false, self.s);
    } else {
        const state_shape_out = [_]c_int{ dims.batch, dims.num_v_heads, dims.dv, dims.dk };
        const prefill = gdnPrefillRoute(cfg.model_type, dims.seq_len, dims.dk, dims.dv, dims.num_k_heads, dims.num_v_heads, vector_gate, gdn_in_itemsize);
        const config = try getGdnRecurCfg(.{
            .batch = dims.batch,
            .seq_len = dims.seq_len,
            .dk = dims.dk,
            .dv = dims.dv,
            .hk = dims.num_k_heads,
            .hv = dims.num_v_heads,
            .in_dt = gdn_in_dtype,
            .st_dt = gdn_state_dtype,
            .route = prefill.route,
            .spec_capture = false,
        });

        const inputs_arr = [_]mlx.mlx_array{ pre.q_scaled, pre.k_scaled, pre.v_heads, pre.g, pre.beta, ssm.ssm_state, T_scalar };
        const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
        defer _ = mlx.mlx_vector_array_free(inputs_vec);

        const gdn_kernel = try gdnRouteKernel(prefill.route, prefill.tb, vector_gate);
        var outputs_vec = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(outputs_vec);
        if (qwen4Standin().gdn_recur) {
            _ = mlx.mlx_array_free(y_bthd);
            y_bthd = try standinRef(pre.v_heads);
        } else {
            const ssm_elems: usize = @as(usize, @intCast(dims.batch)) * @as(usize, @intCast(dims.num_v_heads)) * @as(usize, @intCast(dims.dv)) * @as(usize, @intCast(dims.dk));
            const direct_ssm = pickDirectRingSlot(&ssm.ssm_fixed, ssm.ssm_turn, ssm.ssm_state, ssm_elems, gdn_state_dtype, self.s);
            var used_in_place = false;
            if (direct_ssm) |ds| {
                try mlx.check(mlx.engine.freshArray(&y_bthd, &y_shape, .bfloat16));
                const dsts = [_]mlx.mlx_array{ y_bthd, ds.owner };
                const in_place_rc = blk: {
                    const rep_gdn = rep_stage.enter(.gdn);
                    defer rep_gdn.end();
                    break :blk mlx.kernelApplyInPlace(gdn_kernel, inputs_vec, config, self.s, &dsts);
                };
                if (in_place_rc) |rc| {
                    try mlx.check(rc);
                    var next_ssm = try gdn_decode.viewFixed(ds.owner, &state_shape_out, self.s);
                    defer if (next_ssm.ctx != null) {
                        _ = mlx.mlx_array_free(next_ssm);
                    };
                    try commitSsmState(ssm, &next_ssm, ds, true, self.s);
                    used_in_place = true;
                } else {
                    _ = mlx.mlx_array_free(y_bthd);
                    y_bthd = mlx.mlx_array_new();
                }
            }
            if (!used_in_place) {
                {
                    const rep = rep_stage.enter(.gdn);
                    defer rep.end();
                    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, gdn_kernel, inputs_vec, config, self.s));
                }
                if (mlx.mlx_vector_array_size(outputs_vec) != 2) return error.MetalKernelBadOutputCount;
                try mlx.check(mlx.mlx_vector_array_get(&y_bthd, outputs_vec, 0));

                var new_state = mlx.mlx_array_new();
                defer if (new_state.ctx != null) {
                    _ = mlx.mlx_array_free(new_state);
                };
                try mlx.check(mlx.mlx_vector_array_get(&new_state, outputs_vec, 1));
                try storeSsmState(ssm, &new_state, true, self.s);
            }
        }
    }
    return y_bthd;
}

/// Stage 5: RMSNormGated epilogue (pre-quantized fused, fused BF16, or composed) + output projection.
fn finishGdnOutput(
    self: *Trunk,
    la: *const LinearAttnWeights,
    dims: GdnStageDims,
    y_bthd: *mlx.mlx_array,
    z_proj: *mlx.mlx_array,
    fused_prework: bool,
    lora: ?*const qwen4_common.LayerLoraGpu,
) !mlx.mlx_array {
    const cfg = &self.config;
    const has_out_lora = if (lora) |l| l.gdn_out.present() else false;
    // Fused epilogue -> int8: rms_norm(y) * gate(z) -> (xq, xs) straight into `la.out`,
    // eliminating the `[B, S, Hv*128]` BF16 buffer and freeing `y_bthd`/`z_proj` before `la.out`.
    if (!has_out_lora and !dims.skip_output and trunk_mod.shared().linear_tap == null and dims.dv == 128 and dims.batch > 0 and dims.seq_len > 0 and
        mlx.mlx_array_dtype(y_bthd.*) == .bfloat16 and mlx.mlx_array_dtype(z_proj.*) == .bfloat16 and
        mlx.mlx_array_dtype(la.norm_w) == .bfloat16)
    {
        const rows: usize = @as(usize, @intCast(dims.batch)) * @as(usize, @intCast(dims.seq_len));
        const lctx = self.linearCtx();
        const plan = la.out.preQuantPlan(lctx, rows, dims.value_dim, .bfloat16, false);
        if (plan != .none) {
            const eps_ref = try getGdnEps(self);
            defer if (eps_ref.owned) {
                _ = mlx.mlx_array_free(eps_ref.arr);
            };
            if (try gdnNormGatePreQuant(self.s, y_bthd.*, z_proj.*, 0, dims.value_dim, la.norm_w, eps_ref.arr, !cfg.kda_sigmoid_out_gate, dims.num_v_heads, dims.dv, dims.batch, dims.seq_len, plan)) |qa| {
                defer qa.deinit();
                _ = mlx.mlx_array_free(y_bthd.*);
                y_bthd.* = .{};
                _ = mlx.mlx_array_free(z_proj.*);
                z_proj.* = .{};
                const out_flat_shape = [_]c_int{ dims.batch, dims.seq_len, dims.value_dim };
                return (try la.out.applyPreQuant(lctx, qa, &out_flat_shape)) orelse return error.PreQuantApplyFailed;
            }
        }
    }

    if (fused_prework) {
        const eps_ref = try getGdnEps(self);
        defer if (eps_ref.owned) {
            _ = mlx.mlx_array_free(eps_ref.arr);
        };
        if (try gdnNormGateFused(self.s, y_bthd.*, z_proj.*, 0, dims.value_dim, la.norm_w, eps_ref.arr, !cfg.kda_sigmoid_out_gate, dims.num_v_heads, dims.dv, dims.batch, dims.seq_len)) |flat| {
            defer _ = mlx.mlx_array_free(flat);
            if (!dims.skip_output) {
                _ = mlx.mlx_array_free(y_bthd.*);
                y_bthd.* = .{};
                _ = mlx.mlx_array_free(z_proj.*);
                z_proj.* = .{};
            }
            return if (dims.skip_output) standinRef(flat) else applyGdnOutProj(self, flat, la, lora);
        }
    }

    const z_shape = [_]c_int{ dims.batch, dims.seq_len, dims.num_v_heads, dims.dv };
    var z_heads = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(z_heads);
    try mlx.check(mlx.mlx_reshape(&z_heads, z_proj.*, &z_shape, 4, self.s));

    const y_normed = try self.rmsNorm(y_bthd.*, la.norm_w);
    defer _ = mlx.mlx_array_free(y_normed);
    const out_gated = if (cfg.kda_sigmoid_out_gate) blk: {
        var gate = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(gate);
        try mlx.check(mlx.mlx_sigmoid(&gate, z_heads, self.s));
        var gated = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(gated);
        try mlx.check(mlx.mlx_multiply(&gated, y_normed, gate, self.s));
        break :blk gated;
    } else try self.swiglu(z_heads, y_normed);
    defer _ = mlx.mlx_array_free(out_gated);

    const out_flat_shape = [_]c_int{ dims.batch, dims.seq_len, dims.value_dim };
    var out_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out_flat);
    try mlx.check(mlx.mlx_reshape(&out_flat, out_gated, &out_flat_shape, 3, self.s));

    return if (dims.skip_output) standinRef(out_flat) else applyGdnOutProj(self, out_flat, la, lora);
}

/// Takes ownership of supplied projection slices; recurrent state remains per request.
pub fn gatedDeltaNetProjected(
    self: *Trunk,
    x: mlx.mlx_array,
    la: *const LinearAttnWeights,
    ssm: *SSMCacheEntry,
    layer_idx: usize,
    batch: c_int,
    seq_len: c_int,
    is_prefill: bool,
    projected: ?GdnVerifyInputs,
    skip_output: bool,
) !mlx.mlx_array {
    return gatedDeltaNetProjectedWithLora(self, x, la, ssm, layer_idx, batch, seq_len, is_prefill, projected, skip_output, null);
}

pub fn gatedDeltaNetProjectedWithLora(
    self: *Trunk,
    x: mlx.mlx_array,
    la: *const LinearAttnWeights,
    ssm: *SSMCacheEntry,
    layer_idx: usize,
    batch: c_int,
    seq_len: c_int,
    is_prefill: bool,
    projected: ?GdnVerifyInputs,
    skip_output: bool,
    lora: ?*const qwen4_common.LayerLoraGpu,
) !mlx.mlx_array {
    const cfg = &self.config;
    const num_k_heads: c_int = @intCast(cfg.linear_num_key_heads);
    const num_v_heads: c_int = @intCast(cfg.linear_num_value_heads);
    const dk: c_int = @intCast(cfg.linear_key_head_dim);
    const dv: c_int = @intCast(cfg.linear_value_head_dim);
    const key_dim: c_int = dk * num_k_heads;
    const value_dim: c_int = dv * num_v_heads;
    const dims: GdnStageDims = .{
        .num_k_heads = num_k_heads,
        .num_v_heads = num_v_heads,
        .dk = dk,
        .dv = dv,
        .key_dim = key_dim,
        .value_dim = value_dim,
        .conv_dim = key_dim * 2 + value_dim,
        .kernel = @intCast(cfg.linear_conv_kernel_dim),
        .batch = batch,
        .seq_len = seq_len,
        .is_prefill = is_prefill,
        .skip_output = skip_output,
    };

    var proj = try projectGdnInputs(self, x, la, dims, projected, lora);
    defer proj.deinit();

    try prepareSharedConstants(self);
    const inv_scale_sq = qwen4_state.ofConst(self).gdn_q_scale.?;
    const inv_sqrt_sc = qwen4_state.ofConst(self).gdn_k_scale.?;

    // A restored state continues in the width this load stores. Inside an active arena, land the
    // cast into a persistent `ssm_fixed` ring slot (never overwriting `ssm.ssm_state` with an
    // arena store that could escape into `spec_replay.pre_state` or survive an error abort).
    const state_dtype = cfg.gdnStateDtype();
    if (ssm.ssm_state.ctx != null and mlx.mlx_array_dtype(ssm.ssm_state) != state_dtype) {
        var cast = mlx.mlx_array_new();
        defer if (cast.ctx != null) {
            _ = mlx.mlx_array_free(cast);
        };
        try mlx.check(mlx.mlx_astype(&cast, ssm.ssm_state, state_dtype, self.s));
        if (@import("../tensor/plan/plan_api.zig").arenaActive()) {
            if (ssm.ssm_fixed[0] == null) {
                @import("../tensor/core.zig").setRefusal("qwen4_gdn: ssm_state dtype cast requires ssm_fixed during an active arena execution");
                return error.FixedBlocksHeld;
            }
            const stored = try fixed_ring.storeFixedPair(&ssm.ssm_fixed, &ssm.ssm_turn, cast, @intCast(mlx.mlx_array_size(cast)), self.s);
            _ = mlx.mlx_array_free(ssm.ssm_state);
            ssm.ssm_state = stored;
        } else {
            _ = mlx.mlx_array_free(ssm.ssm_state);
            ssm.ssm_state = cast;
            cast = .{ .ctx = null };
        }
    }

    if (try tryGdnDecodeRecur(self, la, ssm, dims, &proj, inv_scale_sq, inv_sqrt_sc, lora)) |fast_out| {
        return fast_out;
    }

    var pre = try runGdnPrework(self, la, ssm, layer_idx, dims, &proj, inv_scale_sq, inv_sqrt_sc);
    defer pre.deinit();

    var y_bthd = try runGdnRecurrence(self, ssm, dims, &pre, state_dtype);
    defer if (y_bthd.ctx != null) {
        _ = mlx.mlx_array_free(y_bthd);
    };

    return finishGdnOutput(self, la, dims, &y_bthd, &proj.z, pre.fused_prework, lora);
}

var gdn_decode_fold_slots_engaged: bool = false;

/// Sub-batched projected GDN decode for joined-row forwards (`verifyRowsJoined` & `verifyRowsJoinedMixed`):
/// groups contiguous plain (`width == 1`) slots into chunks of `2..4` dispatched via ONE
/// `sushi_gdn_decode_fold_slots` Metal launch (4x TG occupancy, 4x fewer dispatches, zero state copies,
/// bit-exact to solo `sushi_gdn_decode_fold`), delegating any singleton or verify (`width > 1`) slot
/// to `gatedDeltaNetProjected`.
pub fn gatedDeltaNetProjectedSubBatched(
    self: *Trunk,
    inputs: []const mlx.mlx_array,
    la: *const LinearAttnWeights,
    entries: []const *SSMCacheEntry,
    generations: []const u64,
    widths: []const c_int,
    layer_idx: usize,
    projections: *const GdnVerifyInputs,
    is_prefill_override: ?bool,
    out_flat: []mlx.mlx_array,
) !void {
    const n = inputs.len;
    std.debug.assert(entries.len == n and generations.len == n and widths.len == n and out_flat.len == n);
    const cfg = &self.config;
    const prev_cap = self.spec_capture_ssm;
    defer self.spec_capture_ssm = prev_cap;
    const prev_gen = self.fwd_gen;
    defer self.fwd_gen = prev_gen;

    const num_k_heads: c_int = @intCast(cfg.linear_num_key_heads);
    const num_v_heads: c_int = @intCast(cfg.linear_num_value_heads);
    const dk: c_int = @intCast(cfg.linear_key_head_dim);
    const dv: c_int = @intCast(cfg.linear_value_head_dim);
    const key_dim: c_int = dk * num_k_heads;
    const value_dim: c_int = dv * num_v_heads;
    const conv_dim: c_int = key_dim * 2 + value_dim;
    const can_fold_slots = n >= 2 and
        mlx.streamIsGpu(self.s) and
        cfg.linear_conv_kernel_dim == 4 and
        !cfg.kda_vector_gate and
        !qwen4Standin().gdn_recur and
        !diagEnvOnCached(&gdn_check_env, "QWEN4_GDN_CHECK") and
        gdnDecodeRecurEnabled() and
        gdnDecodeFusedEnabled() and
        projections.qkv.ctx != null and projections.z.ctx != null and
        projections.a.ctx != null and projections.b.ctx != null;

    const state_dtype = cfg.gdnStateDtype();
    const geo = gdn_decode.Geometry{ .hk = num_k_heads, .hv = num_v_heads, .dk = dk, .dv = dv };
    const conv_elems: usize = 3 * @as(usize, @intCast(conv_dim));
    const ssm_elems: usize = @as(usize, @intCast(num_v_heads)) * @as(usize, @intCast(dv)) * @as(usize, @intCast(dk));

    var built: usize = 0;
    errdefer for (out_flat[0..built]) |*o| {
        if (o.ctx != null) _ = mlx.mlx_array_free(o.*);
        o.* = .{ .ctx = null };
    };

    var i: usize = 0;
    var offset: c_int = 0;
    while (i < n) {
        if (can_fold_slots and widths[i] == 1 and
            entries[i].initialized and entries[i].conv_state.ctx != null and entries[i].ssm_state.ctx != null)
        {
            // Find maximal contiguous run of eligible plain (`width == 1`) slots.
            var run_end = i + 1;
            while (run_end < n and widths[run_end] == 1 and
                entries[run_end].initialized and entries[run_end].conv_state.ctx != null and entries[run_end].ssm_state.ctx != null) : (run_end += 1)
            {}
            const run_len = run_end - i;
            if (run_len >= 2) {
                try prepareSharedConstants(self);
                const inv_scale_sq = qwen4_state.ofConst(self).gdn_q_scale.?;
                const inv_sqrt_sc = qwen4_state.ofConst(self).gdn_k_scale.?;
                const eps_ref = try getGdnEps(self);
                defer if (eps_ref.owned) {
                    _ = mlx.mlx_array_free(eps_ref.arr);
                };

                var pos = i;
                var off = offset;
                var batched_ok = true;
                while (pos < run_end) {
                    const rem = run_end - pos;
                    const chunk = gdn_decode.gdnFoldSlotsChunk(rem);
                    if (chunk < 2) {
                        batched_ok = false;
                        break;
                    }
                    // Keep any dtype cast local to this chunk dispatch so `ssm.ssm_state` never holds
                    // an arena store if `stepFoldDecodeSlotsInto` declines or errors before commit.
                    var cast_ssms: [gdn_decode.GDN_FOLD_SLOTS_MAX]mlx.mlx_array = @splat(.{ .ctx = null });
                    defer for (cast_ssms) |c| if (c.ctx != null) {
                        _ = mlx.mlx_array_free(c);
                    };
                    var vals = try projections.slice(self.s, off, @intCast(chunk));
                    defer vals.deinit();
                    var conv_ins: [gdn_decode.GDN_FOLD_SLOTS_MAX]mlx.mlx_array = undefined;
                    var ssm_ins: [gdn_decode.GDN_FOLD_SLOTS_MAX]mlx.mlx_array = undefined;
                    var direct_convs: [gdn_decode.GDN_FOLD_SLOTS_MAX]?DirectSlot = @splat(null);
                    var direct_ssms: [gdn_decode.GDN_FOLD_SLOTS_MAX]?DirectSlot = @splat(null);
                    var conv_dsts: [gdn_decode.GDN_FOLD_SLOTS_MAX]?mlx.mlx_array = @splat(null);
                    var ssm_dsts: [gdn_decode.GDN_FOLD_SLOTS_MAX]?mlx.mlx_array = @splat(null);
                    for (entries[pos .. pos + chunk], 0..) |ssm, k| {
                        conv_ins[k] = ssm.conv_state;
                        if (mlx.mlx_array_dtype(ssm.ssm_state) != state_dtype) {
                            var cast = mlx.mlx_array_new();
                            errdefer _ = mlx.mlx_array_free(cast);
                            try mlx.check(mlx.mlx_astype(&cast, ssm.ssm_state, state_dtype, self.s));
                            cast_ssms[k] = cast;
                            ssm_ins[k] = cast;
                        } else {
                            ssm_ins[k] = ssm.ssm_state;
                        }
                        direct_convs[k] = pickDirectRingSlot(&ssm.conv_fixed, ssm.conv_turn, ssm.conv_state, conv_elems, .bfloat16, self.s);
                        direct_ssms[k] = pickDirectRingSlot(&ssm.ssm_fixed, ssm.ssm_turn, ssm.ssm_state, ssm_elems, state_dtype, self.s);
                        conv_dsts[k] = if (direct_convs[k]) |d| d.owner else null;
                        ssm_dsts[k] = if (direct_ssms[k]) |d| d.owner else null;
                    }
                    if (try gdn_decode.stepFoldDecodeSlotsInto(
                        geo,
                        chunk,
                        vals.qkv,
                        vals.a,
                        vals.b,
                        la.conv1d_w,
                        la.A_log,
                        la.dt_bias,
                        inv_scale_sq,
                        inv_sqrt_sc,
                        vals.z,
                        la.norm_w,
                        eps_ref.arr,
                        cfg.gdnGateDtype(),
                        !cfg.kda_sigmoid_out_gate,
                        conv_ins[0..chunk],
                        ssm_ins[0..chunk],
                        conv_dsts[0..chunk],
                        ssm_dsts[0..chunk],
                        self.s,
                    )) |result| {
                        var f = result;
                        defer f.deinit();
                        for (entries[pos .. pos + chunk], 0..) |ssm, k| {
                            try commitConvState(ssm, &f.conv_states[k], direct_convs[k], self.s);
                            try commitSsmState(ssm, &f.ssm_states[k], direct_ssms[k], true, self.s);
                            const ki: c_int = @intCast(k);
                            var g_i = mlx.mlx_array_new();
                            errdefer _ = mlx.mlx_array_free(g_i);
                            try mlx.check(mlx.mlx_slice(&g_i, f.gated, &.{ 0, ki, 0 }, 3, &.{ 1, ki + 1, value_dim }, 3, &.{ 1, 1, 1 }, 3, self.s));
                            out_flat[pos + k] = g_i;
                            built = pos + k + 1;
                        }
                        if (!gdn_decode_fold_slots_engaged) {
                            gdn_decode_fold_slots_engaged = true;
                            log.info("[gdn] decode fold slots engaged: slots={d} Hk={d} Hv={d}\n", .{ chunk, num_k_heads, num_v_heads });
                        }
                        pos += chunk;
                        off += @intCast(chunk);
                    } else {
                        batched_ok = false;
                        break;
                    }
                }
                i = pos;
                offset = off;
                if (batched_ok) continue;
            }
        }
        // Singleton, verify (`width > 1`), or declined fallback -> solo `gatedDeltaNetProjected`.
        if (is_prefill_override == null) self.spec_capture_ssm = widths[i] >= 2;
        const slot_prefill = is_prefill_override orelse (widths[i] > 1);
        const values = try projections.slice(self.s, offset, widths[i]);
        self.fwd_gen = generations[i];
        out_flat[i] = try gatedDeltaNetProjected(self, inputs[i], la, entries[i], layer_idx, 1, widths[i], slot_prefill, values, true);
        built = i + 1;
        offset += widths[i];
        i += 1;
    }
}

pub fn gatedDeltaNet(
    self: *Trunk,
    x: mlx.mlx_array,
    la: *const LinearAttnWeights,
    ssm: *SSMCacheEntry,
    layer_idx: usize,
    batch: c_int,
    seq_len: c_int,
    is_prefill: bool,
) !mlx.mlx_array {
    return gatedDeltaNetProjectedWithLora(self, x, la, ssm, layer_idx, batch, seq_len, is_prefill, null, false, null);
}

pub fn gatedDeltaNetWithLora(
    self: *Trunk,
    x: mlx.mlx_array,
    la: *const LinearAttnWeights,
    ssm: *SSMCacheEntry,
    layer_idx: usize,
    batch: c_int,
    seq_len: c_int,
    is_prefill: bool,
    lora: ?*const qwen4_common.LayerLoraGpu,
) !mlx.mlx_array {
    return gatedDeltaNetProjectedWithLora(self, x, la, ssm, layer_idx, batch, seq_len, is_prefill, null, false, lora);
}

fn verifyGdnRowsJoined(
    self: *Trunk,
    comptime decode: bool,
    inputs: []const mlx.mlx_array,
    entries: []const *SSMCacheEntry,
    generations: []const u64,
    layer: usize,
    w: *const LinearAttnWeights,
    lora: ?*const qwen4_common.LayerLoraGpu,
) !?[]mlx.mlx_array {
    const MAX_BATCH_ROWS = trunk_mod.MAX_BATCH_ROWS;
    const max_rows = qwen4_common.joinedMaxRows(self.s);
    if (inputs.len < 2 or inputs.len > @as(usize, @intCast(max_rows))) return null;
    var trellis = false;
    inline for (.{ "qkv", "z", "a", "b" }) |name| switch (@field(w, name)) {
        .affine => {},
        .trellis => trellis = true,
        else => return null,
    };
    var widths: [MAX_BATCH_ROWS]c_int = undefined;
    var total: c_int = 0;
    for (inputs, 0..) |input, i| {
        const shape = mlx.getShape(input);
        if (shape.len != 3 or shape[0] != 1 or shape[2] != @as(c_int, @intCast(self.config.hidden_size)) or shape[1] < (if (decode) 1 else 2) or shape[1] > 6) return null;
        widths[i] = shape[1];
        total += shape[1];
    }
    if (total > max_rows) return null;
    if (trellis and sushi_trellis.trunk.gemmRows(@intCast(total), self.wideRows())) return null;
    const joined_was = sushi_trellis.trunk.joinedRows(trellis);
    defer _ = sushi_trellis.trunk.joinedRows(joined_was);
    const vec = mlx.mlx_vector_array_new_data(inputs.ptr, inputs.len);
    defer _ = mlx.mlx_vector_array_free(vec);
    var joined = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(joined);
    try mlx.check(mlx.mlx_concatenate_axis(&joined, vec, 1, self.s));
    var projections: GdnVerifyInputs = .{};
    defer projections.deinit();
    const loop_active = if (qwen4_state.ofConst(self).loop) |lp| lp.isActive() else false;
    if (trellis and !try qwen4_common.projectJoinedStackWith(self, .gdn, joined, w, &projections, loop_active)) return null;
    if (w.ab != .absent) {
        const ab_opt: ?mlx.mlx_array = if (w.ab == .trellis)
            try qwen4_common.projectJoinedTrellisWith(self, joined, &w.ab, loop_active)
        else
            try qwen4_common.projectRows(self.s, decode, .gdn, joined, &w.ab, widths[0..inputs.len]);
        if (ab_opt) |ab| {
            projections.a = ab;
            projections.b = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_array_set(&projections.b, ab));
        }
    }
    inline for (.{ "qkv", "z", "a", "b" }) |name| {
        if (@field(projections, name).ctx == null) @field(projections, name) = if (@field(w, name) == .trellis)
            try qwen4_common.projectJoinedTrellisWith(self, joined, &@field(w, name), loop_active)
        else
            try qwen4_common.projectRows(self.s, decode, .gdn, joined, &@field(w, name), widths[0..inputs.len]) orelse return null;
    }
    if (lora) |l| {
        if (l.hasGdnIn()) {
            const hv: c_int = @intCast(self.config.linear_num_value_heads);
            if (w.ab != .absent and mlx.getShape(projections.a)[2] == 2 * hv and (l.gdn_a.present() or l.gdn_b.present())) {
                const ash = mlx.getShape(projections.a);
                var a_only = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(a_only);
                try mlx.check(mlx.mlx_slice(&a_only, projections.a, &.{ 0, 0, 0 }, 3, &.{ ash[0], ash[1], hv }, 3, &.{ 1, 1, 1 }, 3, self.s));
                var b_only = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(b_only);
                try mlx.check(mlx.mlx_slice(&b_only, projections.a, &.{ 0, 0, hv }, 3, &.{ ash[0], ash[1], 2 * hv }, 3, &.{ 1, 1, 1 }, 3, self.s));
                _ = mlx.mlx_array_free(projections.a);
                _ = mlx.mlx_array_free(projections.b);
                projections.a = a_only;
                projections.b = b_only;
            }
            const mid = try qwen4_common.computeStackedMid(self.s, joined, l.gdn_in_a_t);
            defer _ = mlx.mlx_array_free(mid);
            try qwen4_common.applyStackedMidUpInto(self.s, &projections.qkv, mid, l.gdn_qkv);
            try qwen4_common.applyStackedMidUpInto(self.s, &projections.z, mid, l.gdn_z);
            try qwen4_common.applyStackedMidUpInto(self.s, &projections.a, mid, l.gdn_a);
            try qwen4_common.applyStackedMidUpInto(self.s, &projections.b, mid, l.gdn_b);
        }
    }
    var flat: [MAX_BATCH_ROWS]mlx.mlx_array = @splat(.{});
    defer for (flat[0..inputs.len]) |value| {
        if (value.ctx != null) _ = mlx.mlx_array_free(value);
    };
    try gatedDeltaNetProjectedSubBatched(self, inputs, w, entries, generations, widths[0..inputs.len], layer, &projections, !decode, flat[0..inputs.len]);
    const out: *const Linear = &w.out;
    const flat_vec = mlx.mlx_vector_array_new_data(&flat, inputs.len);
    defer _ = mlx.mlx_vector_array_free(flat_vec);
    var joined_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(joined_flat);
    try mlx.check(mlx.mlx_concatenate_axis(&joined_flat, flat_vec, 1, self.s));
    var projected = if (out.* == .trellis) try qwen4_common.projectJoinedTrellisWith(self, joined_flat, out, loop_active) else try qwen4_common.projectRows(self.s, decode, .gdn, joined_flat, out, widths[0..inputs.len]);
    defer if (projected) |value| {
        _ = mlx.mlx_array_free(value);
    };
    const out_lora: ?qwen4_common.LoraGpuPair = if (lora) |l| if (l.gdn_out.present()) l.gdn_out else null else null;
    if (projected != null) if (out_lora) |pair| {
        try qwen4_common.applyStandaloneLoraInto(self.s, &projected.?, joined_flat, pair);
    };
    const result = try self.allocator.alloc(mlx.mlx_array, inputs.len);
    var built: usize = 0;
    errdefer {
        for (result[0..built]) |value| _ = mlx.mlx_array_free(value);
        self.allocator.free(result);
    }
    var offset: c_int = 0;
    for (inputs, 0..) |_, i| {
        if (projected) |value| {
            result[i] = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(result[i]);
            try mlx.check(mlx.mlx_slice(&result[i], value, &.{ 0, offset, 0 }, 3, &.{ 1, offset + widths[i], mlx.getShape(value)[2] }, 3, &.{ 1, 1, 1 }, 3, self.s));
        } else {
            var y = try self.qmatmul(flat[i], out);
            errdefer _ = mlx.mlx_array_free(y);
            if (out_lora) |pair| try qwen4_common.applyStandaloneLoraInto(self.s, &y, flat[i], pair);
            result[i] = y;
        }
        built += 1;
        offset += widths[i];
    }
    if (trellis) qwen4_common.shared().trellis_rows_joined +%= 1;
    if (!decode) {
        qwen4_common.mtp_verify_gdn_rows_calls +%= 1;
        if (projected != null) qwen4_common.mtp_verify_gdn_output_calls +%= 1;
    }
    const Once = struct {
        const mode = decode;
        var logged = false;
    };
    if (!Once.logged) {
        Once.logged = true;
        log.info("[batched] GDN" ++ (if (decode) " decode-row projections engaged (slots={d})\n" else " verify projections engaged (slots={d})\n"), .{inputs.len});
    }
    return result;
}

pub fn gdnDecodeRows(self: *Trunk, inputs: []const mlx.mlx_array, entries: []const *SSMCacheEntry, generations: []const u64, layer: usize, la: *const LinearAttnWeights, lora: ?*const qwen4_common.LayerLoraGpu) !?[]mlx.mlx_array {
    return verifyGdnRowsJoined(self, true, inputs, entries, generations, layer, la, lora);
}

pub fn gdnVerifyRows(self: *Trunk, inputs: []const mlx.mlx_array, entries: []const *SSMCacheEntry, generations: []const u64, layer: usize, la: *const LinearAttnWeights, lora: ?*const qwen4_common.LayerLoraGpu) !?[]mlx.mlx_array {
    return verifyGdnRowsJoined(self, false, inputs, entries, generations, layer, la, lora);
}

/// Prepends cached conv state, applies depthwise conv1d, updates cache.
/// If apply_silu is true, applies SiLU activation after conv.
/// conv_b is an optional bias added after conv1d.
pub fn conv1dWithCache(
    self: *Trunk,
    x: mlx.mlx_array,
    conv_w: mlx.mlx_array,
    conv_b: ?mlx.mlx_array,
    ssm: *SSMCacheEntry,
    batch: c_int,
    cdim: c_int,
    kernel: c_int,
    apply_silu: bool,
) !mlx.mlx_array {
    // Prepend conv_state or zeros
    var conv_input: mlx.mlx_array = .{};
    defer _ = mlx.mlx_array_free(conv_input);
    if (ssm.initialized) {
        const arr = [_]mlx.mlx_array{ ssm.conv_state, x };
        const vec = mlx.mlx_vector_array_new_data(&arr, 2);
        defer _ = mlx.mlx_vector_array_free(vec);
        conv_input = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_concatenate_axis(&conv_input, vec, 1, self.s));
    } else if (batch == 1 and qwen4_state.ofConst(self).gdn_zero_conv != null and mlx.getShape(qwen4_state.ofConst(self).gdn_zero_conv.?)[1] == kernel - 1 and mlx.getShape(qwen4_state.ofConst(self).gdn_zero_conv.?)[2] == cdim) {
        const arr = [_]mlx.mlx_array{ qwen4_state.ofConst(self).gdn_zero_conv.?, x };
        const vec = mlx.mlx_vector_array_new_data(&arr, 2);
        defer _ = mlx.mlx_vector_array_free(vec);
        conv_input = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_concatenate_axis(&conv_input, vec, 1, self.s));
    } else {
        const zero_shape = [_]c_int{ batch, kernel - 1, cdim };
        var zero_state = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(zero_state);
        try mlx.check(mlx.mlx_zeros(&zero_state, &zero_shape, 3, .bfloat16, self.s));
        const arr = [_]mlx.mlx_array{ zero_state, x };
        const vec = mlx.mlx_vector_array_new_data(&arr, 2);
        defer _ = mlx.mlx_vector_array_free(vec);
        conv_input = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_concatenate_axis(&conv_input, vec, 1, self.s));
    }

    // Update conv_state: keep last (kernel-1) positions.
    // By `proof/ssm-gdn/Conv1dWindow.lean`: `overwrite`, once `L >= kernel - 1` the saved
    // tail depends only on `x` (not on old history or the concatenated `conv_input`), so
    // slice directly from `x` when dtypes match.
    {
        const x_shape = mlx.getShape(x);
        const t_rows = x_shape[1];
        const keep = kernel - 1;
        const direct_tail = t_rows >= keep and mlx.mlx_array_dtype(x) == mlx.mlx_array_dtype(conv_input);
        const tail_src = if (direct_tail) x else conv_input;
        const tail_len = if (direct_tail) t_rows else mlx.getShape(conv_input)[1];
        const keep_start = tail_len - keep;
        const start = [_]c_int{ 0, keep_start, 0 };
        const stop = [_]c_int{ batch, tail_len, cdim };
        const strides = [_]c_int{ 1, 1, 1 };
        var new_conv_state = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(new_conv_state);
        try mlx.check(mlx.mlx_slice(&new_conv_state, tail_src, &start, 3, &stop, 3, &strides, 3, self.s));
        // The tail must be an OWNED copy: a slice of the chunk-wide input keeps
        // the whole chunk alive in this layer until its next forward. Only a chunk-wide
        // parent is worth the copy; at decode width the parent is already tiny.
        if (ssm.conv_fixed[0] != null) {
            if (ssm.conv_state.ctx != null) _ = mlx.mlx_array_free(ssm.conv_state);
            ssm.conv_state = .{ .ctx = null };
            ssm.conv_state = try fixed_ring.storeFixedPair(&ssm.conv_fixed, &ssm.conv_turn, new_conv_state, @intCast(mlx.mlx_array_size(new_conv_state)), self.s);
            _ = mlx.mlx_array_free(new_conv_state);
        } else {
            if (@import("../tensor/plan/plan_api.zig").arenaActive()) {
                @import("../tensor/core.zig").setRefusal("qwen4_gdn.conv1dWithCache: conv_fixed missing during an active arena execution");
                return error.FixedBlocksHeld;
            }
            if (compactConvStateEnabled() and t_rows >= PREFILL_EVAL_MIN_SEQ) {
                const owned = try materializedOwnedCopy(self.s, new_conv_state);
                _ = mlx.mlx_array_free(new_conv_state);
                new_conv_state = owned;
                ssm_cache.compact_conv_state_copy_count += 1;
            }
            _ = mlx.mlx_array_free(ssm.conv_state);
            ssm.conv_state = new_conv_state;
        }
        ssm.initialized = true;
    }

    // PLD capture: stash the full conv input ([B, (kernel-1)+T, conv_dim])
    // so partial-accept rollback can slice the accepted-position conv_state
    // without a re-forward. Refcount-shared; freed at the end of the round.
    if (self.spec_capture_ssm) {
        if (ssm.spec_conv_fixed == null and @import("../tensor/plan/plan_api.zig").arenaActive()) {
            @import("../tensor/core.zig").setRefusal("qwen4_gdn.conv1dWithCache: spec_conv_fixed missing during an active arena execution");
            return error.FixedBlocksHeld;
        }
        if (ssm.spec_conv_input.ctx != null) _ = mlx.mlx_array_free(ssm.spec_conv_input);
        ssm.spec_conv_input = .{ .ctx = null };
        if (ssm.spec_conv_fixed != null) {
            ssm.spec_conv_input = try fixed_ring.storeFixed(&ssm.spec_conv_fixed, conv_input, @intCast(mlx.mlx_array_size(conv_input)), self.s);
        } else {
            ssm.spec_conv_input = mlx.mlx_array_new();
            _ = mlx.mlx_array_set(&ssm.spec_conv_input, conv_input);
        }
    }

    // Depthwise conv1d (groups = cdim)
    var conv_out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(conv_out);
    const conv_in_dt = mlx.mlx_array_dtype(conv_input);
    if (conv_in_dt != mlx.mlx_array_dtype(conv_w)) {
        var conv_w_cast = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(conv_w_cast);
        try mlx.check(mlx.mlx_astype(&conv_w_cast, conv_w, conv_in_dt, self.s));
        try mlx.check(mlx.mlx_conv1d(&conv_out, conv_input, conv_w_cast, 1, 0, 1, cdim, self.s));
    } else {
        try mlx.check(mlx.mlx_conv1d(&conv_out, conv_input, conv_w, 1, 0, 1, cdim, self.s));
    }

    // Optional bias
    if (conv_b) |cb| {
        var biased = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(biased);
        try mlx.check(mlx.mlx_add(&biased, conv_out, cb, self.s));
        _ = mlx.mlx_array_free(conv_out);
        conv_out = biased;
    }

    // Optional SiLU activation
    if (apply_silu) {
        const activated = try self.silu(conv_out);
        _ = mlx.mlx_array_free(conv_out);
        return activated;
    }
    return conv_out;
}

/// QWEN4_GDN_CHECK=1: run the composed prework beside the fused kernel
/// and log per-component max |diff| (diagnostic).
pub fn gdnCheckFused(self: *Trunk, la: *const LinearAttnWeights, qkv: mlx.mlx_array, old_state: mlx.mlx_array, b_proj: mlx.mlx_array, a_proj: mlx.mlx_array, pre: *const GdnPrework, layer_idx: usize, hk: c_int, hv: c_int, dk: c_int, dv: c_int, batch: c_int, seq: c_int) !void {
    const s = self.s;
    const key_dim = hk * dk;
    const value_dim = hv * dv;
    const c_dim = key_dim * 2 + value_dim;
    const ones_w_ref = try getGdnOnesW(self, dk);
    defer if (ones_w_ref.owned) {
        _ = mlx.mlx_array_free(ones_w_ref.arr);
    };
    var conv_input = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(conv_input);
    {
        const arr = [_]mlx.mlx_array{ old_state, qkv };
        const vec = mlx.mlx_vector_array_new_data(&arr, 2);
        defer _ = mlx.mlx_vector_array_free(vec);
        try mlx.check(mlx.mlx_concatenate_axis(&conv_input, vec, 1, s));
    }
    var ref_state = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ref_state);
    try mlx.check(mlx.mlx_slice(&ref_state, conv_input, &[_]c_int{ 0, seq, 0 }, 3, &[_]c_int{ batch, seq + 3, c_dim }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    var conv_raw = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(conv_raw);
    try mlx.check(mlx.mlx_conv1d(&conv_raw, conv_input, la.conv1d_w, 1, 0, 1, c_dim, s));
    const conv_out = try self.silu(conv_raw);
    defer _ = mlx.mlx_array_free(conv_out);
    const strides3 = [_]c_int{ 1, 1, 1 };
    var v_flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v_flat);
    try mlx.check(mlx.mlx_slice(&v_flat, conv_out, &[_]c_int{ 0, 0, key_dim * 2 }, 3, &[_]c_int{ batch, seq, c_dim }, 3, &strides3, 3, s));
    var v_heads = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v_heads);
    try mlx.check(mlx.mlx_reshape(&v_heads, v_flat, &[_]c_int{ batch, seq, hv, dv }, 4, s));
    const dv_ = try attn256MaxDiff(pre.v, v_heads, s);
    var dq: f32 = 0;
    var dk_: f32 = 0;
    inline for (.{ .{ @as(c_int, 0), key_dim, qwen4_state.ofConst(self).gdn_q_scale.?, pre.q, &dq }, .{ key_dim, key_dim * 2, qwen4_state.ofConst(self).gdn_k_scale.?, pre.k, &dk_ } }) |case| {
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        try mlx.check(mlx.mlx_slice(&flat, conv_out, &[_]c_int{ 0, 0, case[0] }, 3, &[_]c_int{ batch, seq, case[1] }, 3, &strides3, 3, s));
        var heads = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(heads);
        try mlx.check(mlx.mlx_reshape(&heads, flat, &[_]c_int{ batch, seq, hk, dk }, 4, s));
        var nrm = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(nrm);
        try mlx.check(mlx.mlx_fast_rms_norm(&nrm, heads, ones_w_ref.arr, 1e-6, s));
        var scaled = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scaled);
        try mlx.check(mlx.mlx_multiply(&scaled, nrm, case[2], s));
        case[4].* = try attn256MaxDiff(case[3], scaled, s);
    }
    const dst = try attn256MaxDiff(pre.conv_state, ref_state, s);
    const g_ref = try computeGdnGate(self, la.A_log, a_proj, la.dt_bias);
    defer _ = mlx.mlx_array_free(g_ref);
    const dg = try attn256MaxDiff(pre.g, g_ref, s);
    var beta_ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(beta_ref);
    try mlx.check(mlx.mlx_sigmoid(&beta_ref, b_proj, s));
    const db = try attn256MaxDiff(pre.beta, beta_ref, s);
    log.info("[gdn-check] layer {d} S={d}: q {e} k {e} v {e} state {e} g {e} beta {e}\n", .{ layer_idx, seq, dq, dk_, dv_, dst, dg, db });
}

/// Compute GDN gate via Cooler ops.
/// Returns owned g (`config.gdnGateDtype()`, shape of `a`).
pub fn computeGdnGate(self: *const Trunk, A_log: mlx.mlx_array, a: mlx.mlx_array, dt_bias: mlx.mlx_array) !mlx.mlx_array {
    return gdnGateChain(A_log, a, dt_bias, self.config.gdnGateDtype(), self.s);
}

pub fn gdnProjGpu(self: *Trunk, x: mlx.mlx_array, la: *const LinearAttnWeights) !GdnProj {
    if (try self.stackedPair(x, la.qkvz_stack)) |pair| return .{ .qkv = pair[0], .z = pair[1] };
    const qkv = try self.qmatmul(x, &la.qkv);
    errdefer _ = mlx.mlx_array_free(qkv);
    const z = try self.qmatmul(x, &la.z);
    return .{ .qkv = qkv, .z = z };
}

test "gdnGateChain matches g = exp(-exp(A_log) * softplus(a + dt_bias))" {
    const s = mlx.gpuStream();

    // Hv = 2 heads, B=1, S=1. Hand-computable fixtures:
    //   head 0: A_log=0, a=0, dt_bias=0 → g = exp(-1 * softplus(0)) = exp(-ln2) = 0.5
    //   head 1: A_log=ln2, a=0, dt_bias=0 → g = exp(-2 * ln2) = 0.25
    const a_log_data = [_]f32{ 0.0, @log(2.0) };
    const hv_shape = [_]c_int{2};
    const A_log = mlx.mlx_array_new_data(&a_log_data, &hv_shape, 1, .float32);
    defer _ = mlx.mlx_array_free(A_log);

    const a_data = [_]f32{ 0.0, 0.0 };
    const a_shape = [_]c_int{ 1, 1, 2 };
    const a = mlx.mlx_array_new_data(&a_data, &a_shape, 3, .float32);
    defer _ = mlx.mlx_array_free(a);

    const dt_data = [_]f32{ 0.0, 0.0 };
    const dt_bias = mlx.mlx_array_new_data(&dt_data, &hv_shape, 1, .float32);
    defer _ = mlx.mlx_array_free(dt_bias);

    const g = try gdnGateChain(A_log, a, dt_bias, .bfloat16, s);
    defer _ = mlx.mlx_array_free(g);

    var g_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g_f32);
    try mlx.check(mlx.mlx_astype(&g_f32, g, .float32, s));
    try mlx.check(mlx.mlx_array_eval(g_f32));

    const gd = mlx.mlx_array_data_float32(g_f32) orelse return error.InvalidDtype;
    // bf16 round-trip tolerance
    const tol: f32 = 5e-3;
    try testing.expect(@abs(gd[0] - 0.5) < tol);
    try testing.expect(@abs(gd[1] - 0.25) < tol);
}

test "GDN verify recurrence matches serial state rounding at every position" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const B: c_int = 1;
    const T: c_int = 4;
    const Hk: c_int = 1;
    const Hv: c_int = 2;
    const Dk: c_int = 128; // n_per_t = Dk/32 = 4 (matches real GatedDeltaNet head dim)
    const Dv: c_int = 4;

    // Deterministic pseudo-random inputs in [-0.5, 0.5].
    var prng = std.Random.DefaultPrng.init(0xC0FFEE);
    const rnd = prng.random();
    const qn: usize = @intCast(B * T * Hk * Dk);
    const vn: usize = @intCast(B * T * Hv * Dv);
    const gn: usize = @intCast(B * T * Hv);
    const sn: usize = @intCast(B * Hv * Dv * Dk);
    const qd = try testing.allocator.alloc(f32, qn);
    defer testing.allocator.free(qd);
    const kd = try testing.allocator.alloc(f32, qn);
    defer testing.allocator.free(kd);
    const vd = try testing.allocator.alloc(f32, vn);
    defer testing.allocator.free(vd);
    const gd = try testing.allocator.alloc(f32, gn);
    defer testing.allocator.free(gd);
    const bd = try testing.allocator.alloc(f32, gn);
    defer testing.allocator.free(bd);
    const sd = try testing.allocator.alloc(f32, sn);
    defer testing.allocator.free(sd);
    for (qd) |*x| x.* = rnd.float(f32) - 0.5;
    for (kd) |*x| x.* = rnd.float(f32) - 0.5;
    for (vd) |*x| x.* = rnd.float(f32) - 0.5;
    for (gd) |*x| x.* = 0.5 + 0.4 * rnd.float(f32); // decay in (0.5,0.9)
    for (bd) |*x| x.* = rnd.float(f32);
    for (sd) |*x| x.* = rnd.float(f32) - 0.5;

    const qsh = [_]c_int{ B, T, Hk, Dk };
    const vsh = [_]c_int{ B, T, Hv, Dv };
    const gsh = [_]c_int{ B, T, Hv };
    const ssh = [_]c_int{ B, Hv, Dv, Dk };
    const q32 = mlx.mlx_array_new_data(qd.ptr, &qsh, 4, .float32);
    defer _ = mlx.mlx_array_free(q32);
    const k32 = mlx.mlx_array_new_data(kd.ptr, &qsh, 4, .float32);
    defer _ = mlx.mlx_array_free(k32);
    const v32 = mlx.mlx_array_new_data(vd.ptr, &vsh, 4, .float32);
    defer _ = mlx.mlx_array_free(v32);
    const g32 = mlx.mlx_array_new_data(gd.ptr, &gsh, 3, .float32);
    defer _ = mlx.mlx_array_free(g32);
    const b32 = mlx.mlx_array_new_data(bd.ptr, &gsh, 3, .float32);
    defer _ = mlx.mlx_array_free(b32);
    const st32 = mlx.mlx_array_new_data(sd.ptr, &ssh, 4, .float32);
    defer _ = mlx.mlx_array_free(st32);

    // Cast inputs to bf16 (kernel expects InT/StT = bf16).
    var q = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q);
    var kk = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kk);
    var v = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v);
    var g = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g);
    var beta = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(beta);
    var st = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(st);
    try mlx.check(mlx.mlx_astype(&q, q32, .bfloat16, s));
    try mlx.check(mlx.mlx_astype(&kk, k32, .bfloat16, s));
    try mlx.check(mlx.mlx_astype(&v, v32, .bfloat16, s));
    try mlx.check(mlx.mlx_astype(&g, g32, .bfloat16, s));
    try mlx.check(mlx.mlx_astype(&beta, b32, .bfloat16, s));
    try mlx.check(mlx.mlx_astype(&st, st32, .bfloat16, s));

    const state_a = try gdnTestRunSerial(false, q, kk, v, g, beta, st, B, T, Hk, Hv, Dk, Dv, s);
    defer _ = mlx.mlx_array_free(state_a);
    const state_b = try gdnTestRun(true, false, q, kk, v, g, beta, st, B, T, Hk, Hv, Dk, Dv, s);
    defer _ = mlx.mlx_array_free(state_b);

    try qkvExpectBitsEqual(s, state_a, state_b);

    const acc_run: c_int = 2; // accepted+1 = 2 tokens
    const q2_sh = [_]c_int{ B, acc_run, Hk, Dk };
    const v2_sh = [_]c_int{ B, acc_run, Hv, Dv };
    const g2_sh = [_]c_int{ B, acc_run, Hv };
    const z3 = [_]c_int{ 1, 1, 1, 1 };
    var q2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(q2);
    var k2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(k2);
    var v2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v2);
    var g2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g2);
    var b2 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b2);
    try mlx.check(mlx.mlx_slice(&q2, q, &[_]c_int{ 0, 0, 0, 0 }, 4, &q2_sh, 4, &z3, 4, s));
    try mlx.check(mlx.mlx_slice(&k2, kk, &[_]c_int{ 0, 0, 0, 0 }, 4, &q2_sh, 4, &z3, 4, s));
    try mlx.check(mlx.mlx_slice(&v2, v, &[_]c_int{ 0, 0, 0, 0 }, 4, &v2_sh, 4, &z3, 4, s));
    try mlx.check(mlx.mlx_slice(&g2, g, &[_]c_int{ 0, 0, 0 }, 3, &g2_sh, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
    try mlx.check(mlx.mlx_slice(&b2, beta, &[_]c_int{ 0, 0, 0 }, 3, &g2_sh, 3, &[_]c_int{ 1, 1, 1 }, 3, s));

    const ref2 = try gdnTestRunSerial(false, q2, k2, v2, g2, b2, st, B, acc_run, Hk, Hv, Dk, Dv, s);
    defer _ = mlx.mlx_array_free(ref2);

    // Pull position 1 out of the length-T seq run.
    const state_seq_full = try gdnTestRunSeqAt(q, kk, v, g, beta, st, B, T, Hk, Hv, Dk, Dv, 1, s);
    defer _ = mlx.mlx_array_free(state_seq_full);

    try qkvExpectBitsEqual(s, ref2, state_seq_full);
}

test "GDN vectorized-gate kernel: a per-channel gate that is UNIFORM per head equals the scalar kernel" {
    try mlx.requireGpu();
    // KDA gates each state element by its own key channel. The invariant that
    // pins the indexing: broadcast a per-head decay across that head's Dk
    // channels and the `_vec` kernel must reproduce the scalar kernel BIT FOR
    // BIT — same recurrence, same reduction order, only the gate fetch differs.
    // A wrong stride/base in the `_vec` arm (reading head 0's channel for every
    // head, or walking Hv instead of Hv*Dk per step) survives every "output is
    // finite and roughly decays" check but fails this one.
    const s = mlx.gpuStream();
    const B: c_int = 1;
    const T: c_int = 5;
    const Hk: c_int = 2;
    const Hv: c_int = 2;
    const Dk: c_int = 128;
    const Dv: c_int = 128;

    var prng = std.Random.DefaultPrng.init(0x11CE);
    const rnd = prng.random();
    const qn: usize = @intCast(B * T * Hk * Dk);
    const vn: usize = @intCast(B * T * Hv * Dv);
    const gn: usize = @intCast(B * T * Hv);
    const gvn: usize = @intCast(B * T * Hv * Dk);
    const sn: usize = @intCast(B * Hv * Dv * Dk);
    const qd = try testing.allocator.alloc(f32, qn);
    defer testing.allocator.free(qd);
    const kd = try testing.allocator.alloc(f32, qn);
    defer testing.allocator.free(kd);
    const vd = try testing.allocator.alloc(f32, vn);
    defer testing.allocator.free(vd);
    const gd = try testing.allocator.alloc(f32, gn);
    defer testing.allocator.free(gd);
    const gvd = try testing.allocator.alloc(f32, gvn);
    defer testing.allocator.free(gvd);
    const bd = try testing.allocator.alloc(f32, gn);
    defer testing.allocator.free(bd);
    const sd = try testing.allocator.alloc(f32, sn);
    defer testing.allocator.free(sd);
    for (qd) |*x| x.* = rnd.float(f32) - 0.5;
    for (kd) |*x| x.* = rnd.float(f32) - 0.5;
    for (vd) |*x| x.* = rnd.float(f32) - 0.5;
    for (gd) |*x| x.* = 0.5 + 0.4 * rnd.float(f32);
    for (bd) |*x| x.* = rnd.float(f32);
    for (sd) |*x| x.* = rnd.float(f32) - 0.5;
    // Broadcast each (token, head) decay across that head's Dk channels.
    for (0..gn) |i| {
        for (0..@as(usize, @intCast(Dk))) |c| gvd[i * @as(usize, @intCast(Dk)) + c] = gd[i];
    }

    const qsh = [_]c_int{ B, T, Hk, Dk };
    const vsh = [_]c_int{ B, T, Hv, Dv };
    const gsh = [_]c_int{ B, T, Hv };
    const gvsh = [_]c_int{ B, T, Hv, Dk };
    const ssh = [_]c_int{ B, Hv, Dv, Dk };
    const raw = [_]mlx.mlx_array{
        mlx.mlx_array_new_data(qd.ptr, &qsh, 4, .float32),
        mlx.mlx_array_new_data(kd.ptr, &qsh, 4, .float32),
        mlx.mlx_array_new_data(vd.ptr, &vsh, 4, .float32),
        mlx.mlx_array_new_data(gd.ptr, &gsh, 3, .float32),
        mlx.mlx_array_new_data(gvd.ptr, &gvsh, 4, .float32),
        mlx.mlx_array_new_data(bd.ptr, &gsh, 3, .float32),
        mlx.mlx_array_new_data(sd.ptr, &ssh, 4, .float32),
    };
    defer for (raw) |r| {
        _ = mlx.mlx_array_free(r);
    };
    var bf: [raw.len]mlx.mlx_array = undefined;
    for (raw, 0..) |r, i| {
        bf[i] = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&bf[i], r, .bfloat16, s));
    }
    defer for (bf) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const q = bf[0];
    const kk = bf[1];
    const v = bf[2];
    const g_head = bf[3];
    const g_chan = bf[4];
    const beta = bf[5];
    const st = bf[6];

    const state_scalar = try gdnTestRun(false, false, q, kk, v, g_head, beta, st, B, T, Hk, Hv, Dk, Dv, s);
    defer _ = mlx.mlx_array_free(state_scalar);
    const state_vec = try gdnTestRun(false, true, q, kk, v, g_chan, beta, st, B, T, Hk, Hv, Dk, Dv, s);
    defer _ = mlx.mlx_array_free(state_vec);

    var a32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(a32);
    var b32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(b32);
    try mlx.check(mlx.mlx_astype(&a32, state_scalar, .float32, s));
    try mlx.check(mlx.mlx_astype(&b32, state_vec, .float32, s));
    try mlx.check(mlx.mlx_array_eval(a32));
    try mlx.check(mlx.mlx_array_eval(b32));
    const ad = mlx.mlx_array_data_float32(a32) orelse return error.InvalidDtype;
    const bd2 = mlx.mlx_array_data_float32(b32) orelse return error.InvalidDtype;
    var max_diff: f32 = 0;
    var any_nonzero = false;
    for (0..sn) |i| {
        max_diff = @max(max_diff, @abs(ad[i] - bd2[i]));
        if (@abs(ad[i]) > 1e-3) any_nonzero = true;
    }
    // Guard the guard: an all-zero state would pass any diff check.
    try testing.expect(any_nonzero);
    try testing.expectEqual(@as(f32, 0), max_diff);

    // And the seq-capture variant of the same kernel agrees with its own
    // scalar twin, so spec rollback stays correct on a vector-gated arch.
    const seq_scalar = try gdnTestRun(true, false, q, kk, v, g_head, beta, st, B, T, Hk, Hv, Dk, Dv, s);
    defer _ = mlx.mlx_array_free(seq_scalar);
    const seq_vec = try gdnTestRun(true, true, q, kk, v, g_chan, beta, st, B, T, Hk, Hv, Dk, Dv, s);
    defer _ = mlx.mlx_array_free(seq_vec);
    var c32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(c32);
    var d32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(d32);
    try mlx.check(mlx.mlx_astype(&c32, seq_scalar, .float32, s));
    try mlx.check(mlx.mlx_astype(&d32, seq_vec, .float32, s));
    try mlx.check(mlx.mlx_array_eval(c32));
    try mlx.check(mlx.mlx_array_eval(d32));
    const cd = mlx.mlx_array_data_float32(c32) orelse return error.InvalidDtype;
    const dd = mlx.mlx_array_data_float32(d32) orelse return error.InvalidDtype;
    var seq_diff: f32 = 0;
    for (0..sn) |i| seq_diff = @max(seq_diff, @abs(cd[i] - dd[i]));
    try testing.expectEqual(@as(f32, 0), seq_diff);
}

test "GDN pipelined route: Qwen default on NAX and non-NAX, eligibility" {
    const saved_blocked = gdn_blocked_override;
    defer gdn_blocked_override = saved_blocked;
    var matrix = @import("sushi_trellis").device.forceMatrix(true);
    defer matrix.end();
    gdn_blocked_override = true;
    try testing.expectEqual(GdnRoute.pipelined, gdnPrefillRoute("qwen4_exp", 64, 128, 128, 2, 4, false, 2).route);
    for ([_][]const u8{ "deepseek_v41", "mistral5", "not_a_served_arch" }) |model_type| {
        try testing.expectEqual(GdnRoute.blocked, gdnPrefillRoute(model_type, 64, 128, 128, 2, 4, false, 2).route);
    }
    try testing.expectEqual(GdnRoute.pipelined, gdnPrefillRoute("qwen4_exp", 64, 128, 128, 2, 4, false, 2).route);
    matrix.end();
    matrix = @import("sushi_trellis").device.forceMatrix(false);
    try testing.expectEqual(GdnRoute.pipelined, gdnPrefillRoute("qwen4_exp", 64, 128, 128, 2, 4, false, 2).route);
    matrix.end();
    matrix = @import("sushi_trellis").device.forceMatrix(true);
    try testing.expectEqual(GdnRoute.pipelined, gdnPrefillRoute("qwen4_exp", 64, 128, 128, 2, 4, false, 2).route);
    for ([_]c_int{ 1, 2, 8, 63 }) |seq_len| {
        try testing.expectEqual(GdnRoute.stock, gdnPrefillRoute("qwen4_exp", seq_len, 128, 128, 2, 4, false, 2).route);
    }
    const shapes = [_][4]c_int{
        .{ 64, 128, 2, 4 },
        .{ 128, 16, 2, 4 },
        .{ 128, 48, 2, 4 },
        .{ 128, 128, 0, 4 },
        .{ 128, 128, 3, 4 },
    };
    for (shapes) |shape| {
        try testing.expectEqual(GdnRoute.stock, gdnPrefillRoute("qwen4_exp", 64, shape[0], shape[1], shape[2], shape[3], false, 2).route);
    }
    try testing.expectEqual(GdnRoute.stock, gdnPrefillRoute("qwen4_exp", 64, 128, 128, 2, 4, true, 2).route);
    try testing.expectEqual(GdnRoute.stock, gdnPrefillRoute("qwen4_exp", 64, 128, 128, 2, 4, false, 16).route);
    const fp32 = gdnPrefillRoute("qwen4_exp", 64, 128, 128, 2, 4, false, 4);
    try testing.expectEqual(GdnRoute.pipelined, fp32.route);
    try testing.expectEqual(@as(u32, 16), fp32.tb);
    gdn_blocked_override = false;
    try testing.expectEqual(GdnRoute.stock, gdnPrefillRoute("qwen4_exp", 64, 128, 128, 2, 4, false, 2).route);
}

test "GDN blocked-seq and pipelined kernels: no worse than stock vs f64 ground truth (T/GQA/Dv/TB sweep)" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    // T deliberately hits non-multiples of every supported TB (16/32/48);
    // Hk<Hv exercises GQA head mapping; Dv 32..128 exercises 1..4 DB blocks.
    const cases = [_]GdnCase{
        .{ .B = 1, .T = 68, .Hk = 2, .Hv = 4, .Dv = 128, .tb = 32 },
        .{ .B = 2, .T = 68, .Hk = 1, .Hv = 2, .Dv = 32, .tb = 32 },
        .{ .B = 1, .T = 68, .Hk = 2, .Hv = 2, .Dv = 32, .tb = 48 },
        .{ .B = 1, .T = 68, .Hk = 2, .Hv = 4, .Dv = 128, .tb = 48, .in_dtype = .float32 },
        .{ .B = 1, .T = 68, .Hk = 1, .Hv = 2, .Dv = 64, .tb = 16, .in_dtype = .float32, .state_dtype = .float32 },
        .{ .B = 1, .T = 68, .Hk = 2, .Hv = 4, .Dv = 64, .tb = 32, .in_dtype = .float16 },
        .{ .B = 1, .T = 68, .Hk = 2, .Hv = 4, .Dv = 128, .tb = 32, .in_dtype = .float16, .state_dtype = .float32 },
    };
    for (cases) |case| try gdnBlockedParityCase(case, s);

    // Verify Cooler precompiled sushi.metallib resolves gated_delta_pipelined_tb12 & blocked_tb16 at InT=float32 with zero MLX calls.
    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();
    const al = testing.allocator;
    const B: c_int = 1;
    const T: c_int = 68;
    const Hk: c_int = 1;
    const Hv: c_int = 2;
    const Dk: c_int = 128;
    const Dv: c_int = 64;
    const qn: usize = @intCast(B * T * Hk * Dk);
    const vn: usize = @intCast(B * T * Hv * Dv);
    const gn: usize = @intCast(B * T * Hv);
    const sn: usize = @intCast(B * Hv * Dv * Dk);
    var prng = std.Random.DefaultPrng.init(0xF32_C001);
    const rnd = prng.random();
    const qd = try al.alloc(f32, qn);
    defer al.free(qd);
    const kd = try al.alloc(f32, qn);
    defer al.free(kd);
    const vd = try al.alloc(f32, vn);
    defer al.free(vd);
    const gd = try al.alloc(f32, gn);
    defer al.free(gd);
    const bd = try al.alloc(f32, gn);
    defer al.free(bd);
    const sd = try al.alloc(f32, sn);
    defer al.free(sd);
    for (qd) |*x| x.* = bf16Trunc(rnd.float(f32) - 0.5);
    for (kd) |*x| x.* = bf16Trunc(rnd.float(f32) - 0.5);
    for (vd) |*x| x.* = bf16Trunc(rnd.float(f32) - 0.5);
    for (gd) |*x| x.* = bf16Trunc(0.5 + 0.4 * rnd.float(f32));
    for (bd) |*x| x.* = bf16Trunc(rnd.float(f32));
    for (sd) |*x| x.* = bf16Trunc(rnd.float(f32) - 0.5);
    const ref = try gdnHostRef(al, qd, kd, vd, gd, bd, sd, @intCast(B), @intCast(T), @intCast(Hk), @intCast(Hv), @intCast(Dk), @intCast(Dv));
    defer al.free(ref.y);
    defer al.free(ref.state);
    const q = try mlx.newData(qd.ptr, &[_]c_int{ B, T, Hk, Dk }, .float32);
    defer _ = mlx.mlx_array_free(q);
    const kk = try mlx.newData(kd.ptr, &[_]c_int{ B, T, Hk, Dk }, .float32);
    defer _ = mlx.mlx_array_free(kk);
    const v = try mlx.newData(vd.ptr, &[_]c_int{ B, T, Hv, Dv }, .float32);
    defer _ = mlx.mlx_array_free(v);
    const g32 = try mlx.newData(gd.ptr, &[_]c_int{ B, T, Hv }, .float32);
    defer _ = mlx.mlx_array_free(g32);
    var gbf = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(gbf);
    try mlx.check(mlx.mlx_astype(&gbf, g32, .bfloat16, es));
    const beta = try mlx.newData(bd.ptr, &[_]c_int{ B, T, Hv }, .float32);
    defer _ = mlx.mlx_array_free(beta);
    const st = try mlx.newData(sd.ptr, &[_]c_int{ B, Hv, Dv, Dk }, .float32);
    defer _ = mlx.mlx_array_free(st);
    for ([_]mlx.mlx_array{ gbf, g32 }) |g_arr| {
        for ([_]GdnRoute{ .blocked, .pipelined }) |route| {
            const got = try gdnRunYState(route, 16, q, kk, v, g_arr, beta, st, B, T, Hk, Hv, Dk, Dv, es);
            defer _ = mlx.mlx_array_free(got.y);
            defer _ = mlx.mlx_array_free(got.state);
            const got_y = try evalToF32(al, got.y, vn, es);
            defer al.free(got_y);
            const got_st = try evalToF32(al, got.state, sn, es);
            defer al.free(got_st);
            try testing.expect(maxAbsDiff(got_y, ref.y) < 0.05);
            try testing.expect(maxAbsDiff(got_st, ref.state) < 0.05);
        }
    }
}

test "GDN blocked-seq kernel: chunk-boundary state continuity (split run == full run)" {
    try mlx.requireGpu();
    try gdnChunkContinuity(.blocked, 48, .bfloat16);
}

test "GDN pipelined kernel: chunk-boundary state continuity (split run == full run)" {
    try mlx.requireGpu();
    for ([_]c_int{ 48, 49 }) |split| {
        for ([_]mlx.mlx_dtype{ .bfloat16, .float32 }) |state_dtype| {
            try gdnChunkContinuity(.pipelined, split, state_dtype);
        }
    }
}

test "gdnBlockTFor: the block size follows the INPUT WIDTH, not a bf16 assumption" {
    // bf16/f16 stage 2 bytes — every supported block size fits, so the
    // requested one stands.
    try testing.expectEqual(@as(?u32, 16), gdnBlockTFor(16, 128, 2));
    try testing.expectEqual(@as(?u32, 32), gdnBlockTFor(32, 128, 2));
    try testing.expectEqual(@as(?u32, 48), gdnBlockTFor(48, 128, 2));

    // fp32 activations (what an f16 checkpoint promotes to) stage 4 bytes:
    // TB=32 needs ~40 KiB and TB=48 ~60 KiB, both past Metal's 32 KiB
    // threadgroup budget, so each clamps DOWN rather than emitting a kernel
    // that fails to compile and takes the server with it.
    try testing.expectEqual(@as(?u32, 16), gdnBlockTFor(16, 128, 4));
    try testing.expectEqual(@as(?u32, 16), gdnBlockTFor(32, 128, 4));
    try testing.expectEqual(@as(?u32, 16), gdnBlockTFor(48, 128, 4));

    // The staging budget the clamp is derived from — pinned so a change to
    // the kernel's threadgroup declarations has to come here too.
    try testing.expect(gdnBlockedTgBytes(48, 128, 2) <= METAL_TG_BYTES);
    try testing.expect(gdnBlockedTgBytes(16, 128, 4) <= METAL_TG_BYTES);
    try testing.expect(gdnBlockedTgBytes(32, 128, 4) > METAL_TG_BYTES);

    // Nothing fits at all → decline the blocked route (null), never fall
    // through to an over-budget dispatch.
    try testing.expectEqual(@as(?u32, null), gdnBlockTFor(48, 128, 16));
    // A request below the smallest supported block declines too.
    try testing.expectEqual(@as(?u32, null), gdnBlockTFor(8, 128, 2));
}

test "gdnBlockedEligible: width floor + exact-128 Dk + Dv/head-group alignment" {
    // Live 27B GDN geometry at prefill width: eligible.
    try testing.expect(gdnBlockedEligible(2048, 128, 128, 16, 32));
    try testing.expect(gdnBlockedEligible(GDN_BLOCKED_MIN_T, 128, 128, 16, 32));
    // Below the width floor (decode, spec verify widths): stock kernel.
    try testing.expect(!gdnBlockedEligible(GDN_BLOCKED_MIN_T - 1, 128, 128, 16, 32));
    try testing.expect(!gdnBlockedEligible(1, 128, 128, 16, 32));
    // Off-geometry: Dk != 128, Dv not a multiple of 32, ragged GQA grouping.
    try testing.expect(!gdnBlockedEligible(2048, 96, 128, 16, 32));
    try testing.expect(!gdnBlockedEligible(2048, 256, 128, 16, 32));
    try testing.expect(!gdnBlockedEligible(2048, 128, 48, 16, 32));
    try testing.expect(!gdnBlockedEligible(2048, 128, 16, 16, 32));
    try testing.expect(!gdnBlockedEligible(2048, 128, 128, 3, 32));
    try testing.expect(!gdnBlockedEligible(64, 128, 128, 16, 0));
    try testing.expect(!gdnBlockedEligible(64, 128, 128, 16, -16));
}

test "gdn packed prework: bit-identical to the composed chain at decode and prefill widths incl. gate/beta + folded layout" {
    try mlx.requireGpu();
    try gdnPreworkCase(.bfloat16);
    try gdnPreworkCase(.float32);
}

test "gdn packed prework: fused at production Hk/Hv serves B=6,8,16 S=1 per row" {
    try mlx.requireGpu();
    try gdnPreworkBatchedCase(.bfloat16);
    try gdnPreworkBatchedCase(.float32);
}

test "gdn norm-gate fused: bit-identical to rms_norm + silu(z) * y at decode and prefill widths, z at a folded offset" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    gdn_prefill_fused_override = true;
    defer gdn_prefill_fused_override = null;
    gdn_decode_fused_override = true;
    defer gdn_decode_fused_override = null;
    var prng = std.Random.DefaultPrng.init(0x9A7E);
    const rnd = prng.random();
    const hv: c_int = 4;
    const dv: c_int = 128;
    const value_dim = hv * dv;
    const w_shape = [_]c_int{dv};
    const norm_w = try attn256RandBf16(rnd, &w_shape, s);
    defer _ = mlx.mlx_array_free(norm_w);
    const eps: f32 = 1e-6;
    const eps_arr = mlx.mlx_array_new_float(eps);
    defer _ = mlx.mlx_array_free(eps_arr);

    for ([_]c_int{ 1, 4, 9, 10, 16, 17, 65, 513, 8703 }) |seq| {
        const y_shape = [_]c_int{ 1, seq, hv, dv };
        const y = try attn256RandBf16Scaled(rnd, &y_shape, 8.0, s);
        defer _ = mlx.mlx_array_free(y);
        // z lives at column offset 96 of a wider row.
        const z_off: c_int = 96;
        const width: c_int = z_off + value_dim + 40;
        const raw_shape = [_]c_int{ 1, seq, width };
        const raw = try attn256RandBf16Scaled(rnd, &raw_shape, 12.0, s);
        defer _ = mlx.mlx_array_free(raw);

        if (seq >= 17) {
            gdn_prefill_fused_override = false;
            try testing.expect((try gdnNormGateFused(s, y, raw, z_off, width, norm_w, eps_arr, false, hv, dv, 1, seq)) == null);
            gdn_prefill_fused_override = true;
        }

        // Composed: rms_norm(y, w), then either silu(z) * normed (swish) or
        // normed * sigmoid(z) (sigmoid gate), flattened.
        var normed = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(normed);
        try mlx.check(mlx.mlx_fast_rms_norm(&normed, y, norm_w, eps, s));
        const z_flat = try sliceLastDim(raw, z_off, z_off + value_dim, s);
        defer _ = mlx.mlx_array_free(z_flat);
        var z_heads = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(z_heads);
        try mlx.check(mlx.mlx_reshape(&z_heads, z_flat, &y_shape, 4, s));
        var sig = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sig);
        try mlx.check(mlx.mlx_sigmoid(&sig, z_heads, s));
        for ([_]bool{ true, false }) |swish| {
            const fused = (try gdnNormGateFused(s, y, raw, z_off, width, norm_w, eps_arr, swish, hv, dv, 1, seq)) orelse return error.FusedDeclined;
            defer _ = mlx.mlx_array_free(fused);
            var gated = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(gated);
            if (swish) {
                var act = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(act);
                try mlx.check(mlx.mlx_multiply(&act, z_heads, sig, s));
                try mlx.check(mlx.mlx_multiply(&gated, act, normed, s));
            } else {
                try mlx.check(mlx.mlx_multiply(&gated, normed, sig, s));
            }
            const flat_shape = [_]c_int{ 1, seq, value_dim };
            var ref = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ref);
            try mlx.check(mlx.mlx_reshape(&ref, gated, &flat_shape, 3, s));
            try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(fused, ref, s));
        }
    }
    // Decline: fusions off.
    gdn_decode_fused_override = false;
    const y_shape = [_]c_int{ 1, 1, hv, dv };
    const y = try attn256RandBf16(rnd, &y_shape, s);
    defer _ = mlx.mlx_array_free(y);
    const z_shape = [_]c_int{ 1, 1, value_dim };
    const z = try attn256RandBf16(rnd, &z_shape, s);
    defer _ = mlx.mlx_array_free(z);
    try std.testing.expect((try gdnNormGateFused(s, y, z, 0, value_dim, norm_w, eps_arr, true, hv, dv, 1, 1)) == null);
}

test "gdn_decode.step: bit-identical to prework -> recurrence -> norm-gate at S 1..8; every captured row is serial decode" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    gdn_prework_override = true;
    defer gdn_prework_override = null;
    gdn_decode_fused_override = true;
    defer gdn_decode_fused_override = null;
    for ([_][2]c_int{ .{ 16, 48 }, .{ 2, 8 } }) |heads| {
        const ts = [_]c_int{ 1, 2, 4, gdn_decode.MAX_SEQ };
        for (ts, 0..) |t, ti| {
            if (ti > 0 and t <= ts[ti - 1]) continue;
            try gdnRecurParityCase(s, heads[0], heads[1], t, false, false);
            try gdnRecurParityCase(s, heads[0], heads[1], t, false, true);
        }
    }

    // The chain's prework and norm-gate serve bf16 activations only: f16 activations or a width
    // past MAX_SEQ keep the chain. An f32 state is served, and keeps its width.
    var prng = std.Random.DefaultPrng.init(0xF16);
    const rnd = prng.random();
    const hk: c_int = 2;
    const hv: c_int = 8;
    const c_dim: c_int = 2 * hk * 128 + hv * 128;
    const scale = try bf16Scalar(0.1, s);
    defer _ = mlx.mlx_array_free(scale);
    for ([_][2]mlx.mlx_dtype{ .{ .float16, .bfloat16 }, .{ .bfloat16, .bfloat16 } }, 0..) |dts, case| {
        const dt = dts[0];
        const t_len: c_int = if (case == 1) gdn_decode.MAX_SEQ + 1 else 1;
        const qkv = try gdnRecurRand(rnd, &.{ 1, t_len, c_dim }, 1.0, dt, s);
        defer _ = mlx.mlx_array_free(qkv);
        const ab = try gdnRecurRand(rnd, &.{ 1, t_len, hv }, 1.0, dt, s);
        defer _ = mlx.mlx_array_free(ab);
        const conv_state = try gdnRecurRand(rnd, &.{ 1, 3, c_dim }, 1.0, dt, s);
        defer _ = mlx.mlx_array_free(conv_state);
        const ssm_state = try gdnRecurRand(rnd, &.{ 1, hv, 128, 128 }, 1.0, dts[1], s);
        defer _ = mlx.mlx_array_free(ssm_state);
        const conv_w = try gdnRecurRand(rnd, &.{ c_dim, 4, 1 }, 1.0, dt, s);
        defer _ = mlx.mlx_array_free(conv_w);
        const per_head = try gdnRecurRand(rnd, &.{hv}, 1.0, dt, s);
        defer _ = mlx.mlx_array_free(per_head);
        const in = gdn_decode.Inputs{ .qkv = qkv, .a = ab, .b = ab, .conv_state = conv_state, .ssm_state = ssm_state, .conv_w = conv_w, .A_log = per_head, .dt_bias = per_head, .q_scale = scale, .k_scale = scale };
        try testing.expect((try gdn_decode.step(.{ .hk = hk, .hv = hv, .dk = 128, .dv = 128 }, t_len, in, true, s)) == null);
    }
}

test "gdn_decode.step in gatedDeltaNetProjected: equals the chain at decode and verify widths; rollback to every row is serial decode" {
    try mlx.requireGpu();
    try gdnRecurLayerCase(false, &.{.dense});
    try gdnRecurLayerCase(true, &.{.dense});
}

test "trunk STQ: a GDN layer on trellis projections verifies bit-identically to serial decode at every width the engine plans" {
    try gdnRecurLayerCase(true, &.{ .trellis, .stacked });
}

/// How a test GDN layer stores its qkv, z and out projections.
const GdnProjections = enum { dense, trellis, stacked };

test "gdn state f32: prefill, decode, a restored bf16 state and verify capture all store f32; rollback is serial decode" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var cache = try KVCache.init(testing.allocator, 0);
    defer cache.deinit();
    var xfm = std.mem.zeroInit(Trunk, .{ .s = s, .allocator = testing.allocator, .cache = cache });
    defer inline for (.{ &qwen4_state.of(&xfm).gdn_q_scale, &qwen4_state.of(&xfm).gdn_k_scale, &qwen4_state.of(&xfm).gdn_eps, &qwen4_state.of(&xfm).gdn_ones_w }) |p| {
        if (p.*) |arr| _ = mlx.mlx_array_free(arr);
    };
    const hk: c_int = 2;
    const hv: c_int = 8;
    const hidden: c_int = 128;
    const c_dim: c_int = 2 * hk * 128 + hv * 128;
    xfm.config.linear_num_key_heads = @intCast(hk);
    xfm.config.linear_num_value_heads = @intCast(hv);
    xfm.config.linear_key_head_dim = 128;
    xfm.config.linear_value_head_dim = 128;
    xfm.config.linear_conv_kernel_dim = 4;
    xfm.config.rms_norm_eps = 1e-6;
    var prng = std.Random.DefaultPrng.init(0xF32);
    const rnd = prng.random();
    var la = LinearAttnWeights{
        .qkv_w = try gdnRecurRand(rnd, &.{ hidden, c_dim }, 0.5, .bfloat16, s),
        .qkv_s = .{},
        .qkv_b = .{},
        .z_w = try gdnRecurRand(rnd, &.{ hidden, hv * 128 }, 0.5, .bfloat16, s),
        .z_s = .{},
        .z_b = .{},
        .a_w = try gdnRecurRand(rnd, &.{ hidden, hv }, 2.0, .bfloat16, s),
        .a_s = .{},
        .a_b = .{},
        .b_w = try gdnRecurRand(rnd, &.{ hidden, hv }, 2.0, .bfloat16, s),
        .b_s = .{},
        .b_b = .{},
        .conv1d_w = try gdnRecurRand(rnd, &.{ c_dim, 4, 1 }, 1.0, .bfloat16, s),
        .A_log = try gdnRecurRand(rnd, &.{hv}, 2.0, .bfloat16, s),
        .dt_bias = try gdnRecurRand(rnd, &.{hv}, 2.0, .bfloat16, s),
        .norm_w = try gdnRecurRand(rnd, &.{128}, 2.0, .bfloat16, s),
        .out_w = try gdnRecurRand(rnd, &.{ hv * 128, hidden }, 0.1, .bfloat16, s),
        .out_s = .{},
        .out_b = .{},
    };
    try bindLinears(&la, &xfm.config);
    defer inline for (.{ la.qkv_w, la.z_w, la.a_w, la.b_w, la.conv1d_w, la.A_log, la.dt_bias, la.norm_w, la.out_w }) |arr| {
        _ = mlx.mlx_array_free(arr);
    };
    const f32_dt: mlx.mlx_dtype = .float32;
    gdn_decode_recur_override = true;
    defer gdn_decode_recur_override = null;

    var fresh = SSMCacheEntry{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = false };
    defer inline for (.{ fresh.conv_state, fresh.ssm_state }) |arr| {
        if (arr.ctx != null) _ = mlx.mlx_array_free(arr);
    };
    {
        const x = try gdnRecurRand(rnd, &.{ 1, 5, hidden }, 2.0, .bfloat16, s);
        defer _ = mlx.mlx_array_free(x);
        _ = mlx.mlx_array_free(try gatedDeltaNetProjected(&xfm, x, &la, &fresh, 0, 1, 5, true, null, false));
        try testing.expectEqual(f32_dt, mlx.mlx_array_dtype(fresh.ssm_state));
    }

    const conv0 = try gdnRecurRand(rnd, &.{ 1, 3, c_dim }, 4.0, .bfloat16, s);
    defer _ = mlx.mlx_array_free(conv0);
    const restored = try gdnRecurRand(rnd, &.{ 1, hv, 128, 128 }, 1.0, .bfloat16, s);
    defer _ = mlx.mlx_array_free(restored);
    var live = SSMCacheEntry{ .conv_state = try gdnRecurRef(conv0), .ssm_state = try gdnRecurRef(restored), .initialized = true };
    defer {
        ssmFreeSpecCapture(&live);
        _ = mlx.mlx_array_free(live.conv_state);
        _ = mlx.mlx_array_free(live.ssm_state);
    }
    {
        const x = try gdnRecurRand(rnd, &.{ 1, 1, hidden }, 2.0, .bfloat16, s);
        defer _ = mlx.mlx_array_free(x);
        _ = mlx.mlx_array_free(try gatedDeltaNetProjected(&xfm, x, &la, &live, 0, 1, 1, false, null, false));
        try testing.expectEqual(f32_dt, mlx.mlx_array_dtype(live.ssm_state));
    }

    var serial = SSMCacheEntry{ .conv_state = try gdnRecurRef(live.conv_state), .ssm_state = try gdnRecurRef(live.ssm_state), .initialized = true };
    defer {
        _ = mlx.mlx_array_free(serial.conv_state);
        _ = mlx.mlx_array_free(serial.ssm_state);
    }
    const seq: c_int = 3;
    const x = try gdnRecurRand(rnd, &.{ 1, seq, hidden }, 2.0, .bfloat16, s);
    defer _ = mlx.mlx_array_free(x);
    xfm.spec_capture_ssm = true;
    const out = try gatedDeltaNetProjected(&xfm, x, &la, &live, 0, 1, seq, false, null, false);
    xfm.spec_capture_ssm = false;
    defer _ = mlx.mlx_array_free(out);
    try testing.expectEqual(f32_dt, mlx.mlx_array_dtype(live.ssm_state));
    try testing.expectEqual(f32_dt, mlx.mlx_array_dtype(if (gdn_decode.replayConst(&live.spec_replay)) |rep| rep.pre_state else live.spec_state_seq));

    const x0 = try gdnRecurRows(x, 0, 1, s);
    defer _ = mlx.mlx_array_free(x0);
    _ = mlx.mlx_array_free(try gatedDeltaNetProjected(&xfm, x0, &la, &serial, 0, 1, 1, false, null, false));
    try ssmRollbackFromCapture(&live, 0, @intCast(seq), s);
    try qkvExpectBitsEqual(s, live.ssm_state, serial.ssm_state);
    try qkvExpectBitsEqual(s, live.conv_state, serial.conv_state);
}

test "gdn decay: at an f32 state and gate every route forgets at the exact rate; at --qwen-gdn 16 the routes agree" {
    try mlx.requireGpu();
    try gdnDecayCase(true);
    try gdnDecayCase(false);
}

test "gdn gate at f32: graph chain and prework kernel agree far inside a bf16 step and carry the f32 width" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    var cache = try KVCache.init(testing.allocator, 0);
    defer cache.deinit();
    var xfm = std.mem.zeroInit(Trunk, .{ .s = s, .allocator = testing.allocator, .cache = cache });
    var prng = std.Random.DefaultPrng.init(0x6A7F);
    const rnd = prng.random();
    const hk: c_int = 2;
    const hv: c_int = 48;
    const c_dim: c_int = 2 * hk * 128 + hv * 128;
    const q_scale = try bf16Scalar(1.0 / 128.0, s);
    defer _ = mlx.mlx_array_free(q_scale);
    const k_scale = try bf16Scalar(@sqrt(1.0 / 128.0), s);
    defer _ = mlx.mlx_array_free(k_scale);
    const A_log = try attn256RandBf16(rnd, &[_]c_int{hv}, s);
    defer _ = mlx.mlx_array_free(A_log);
    const dt_bias = try attn256RandBf16(rnd, &[_]c_int{hv}, s);
    defer _ = mlx.mlx_array_free(dt_bias);
    var worst: f64 = 0;
    for ([_]c_int{ 1, 9, 65, 513 }) |seq| {
        const qkv = try attn256RandBf16(rnd, &[_]c_int{ 1, seq, c_dim }, s);
        defer _ = mlx.mlx_array_free(qkv);
        const conv_state = try attn256RandBf16(rnd, &[_]c_int{ 1, 3, c_dim }, s);
        defer _ = mlx.mlx_array_free(conv_state);
        const conv_w = try attn256RandBf16(rnd, &[_]c_int{ c_dim, 4, 1 }, s);
        defer _ = mlx.mlx_array_free(conv_w);
        const b_in = try attn256RandBf16Scaled(rnd, &[_]c_int{ 1, seq, hv }, 16.0, s);
        defer _ = mlx.mlx_array_free(b_in);
        const a_in = try attn256RandBf16Scaled(rnd, &[_]c_int{ 1, seq, hv }, 16.0, s);
        defer _ = mlx.mlx_array_free(a_in);
        const pre = (try gdnPreworkFused(s, .{ .qkv = qkv, .qkv_off = 0, .qkv_stride = c_dim, .b = b_in, .b_off = 0, .b_stride = hv, .a = a_in, .a_off = 0, .a_stride = hv, .A_log = A_log, .dt_bias = dt_bias, .conv_state = conv_state, .conv_w = conv_w, .q_scale = q_scale, .k_scale = k_scale, .hk = hk, .hv = hv, .dk = 128, .dv = 128, .seq = seq, .gate_dtype = .float32 })) orelse return error.FusedDeclined;
        defer inline for (.{ pre.q, pre.k, pre.v, pre.conv_state, pre.g, pre.beta }) |arr| {
            _ = mlx.mlx_array_free(arr);
        };
        const g_closure = try computeGdnGate(&xfm, A_log, a_in, dt_bias);
        defer _ = mlx.mlx_array_free(g_closure);
        const g_chain = try gdnGateChain(A_log, a_in, dt_bias, .float32, s);
        defer _ = mlx.mlx_array_free(g_chain);
        for ([_]mlx.mlx_array{ pre.g, g_closure, g_chain }) |g| try testing.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(g));
        const want = try gdnDecayHost(g_chain, s);
        defer testing.allocator.free(want);
        for ([_]mlx.mlx_array{ pre.g, g_closure }) |g| {
            const got = try gdnDecayHost(g, s);
            defer testing.allocator.free(got);
            for (want, got) |w, x| worst = @max(worst, @abs(@as(f64, w) - @as(f64, x)) / @max(@abs(@as(f64, w)), 1e-30));
        }
    }
    // precise::exp and MLX's exp differ by more than a few f32 ulps on some Apple GPUs at a large
    // argument; a bf16 gate is ~2e-3 off near one, so 1e-4 still tells the widths apart.
    if (worst > 1e-4) std.debug.print("gdn gate f32 worst relative error {e}\n", .{worst});
    try testing.expect(worst <= 1e-4);
}

test "gdn verify fold: output and every rollback state remain bit-identical" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    gdn_prework_override = true;
    defer gdn_prework_override = null;
    gdn_decode_fused_override = true;
    defer gdn_decode_fused_override = null;
    for ([_][2]c_int{ .{ 2, 8 }, .{ 16, 48 } }) |heads| {
        const ts = [_]c_int{ 2, 4, gdn_decode.MAX_SEQ };
        for (ts, 0..) |t, ti| {
            if (ti > 0 and t <= ts[ti - 1]) continue;
            try gdnRecurParityCase(s, heads[0], heads[1], t, true, false);
            try gdnRecurParityCase(s, heads[0], heads[1], t, true, true);
        }
    }
}

test "gdn verify fold: unsupported threadgroup declines without poisoning later work" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    gdn_prework_override = true;
    defer gdn_prework_override = null;
    gdn_decode_fused_override = true;
    defer gdn_decode_fused_override = null;
    gdn_decode.fold_nt_override = 2048;
    defer gdn_decode.fold_nt_override = null;
    try gdnRecurParityCase(s, 2, 8, 2, true, false);
    try testing.expect(gdn_decode.foldDeclined(2));
    try testing.expect(!mlx.errorPending());
    gdn_decode.fold_nt_override = null;
    try gdnRecurParityCase(s, 2, 8, 2, true, false);
    try testing.expect(!mlx.errorPending());
}

test "gdn verify fold: default uses nocap + replay across verify widths and overrides stay within the kernel envelope" {
    const saved = gdn_verify_fold_override;
    defer gdn_verify_fold_override = saved;
    gdn_verify_fold_override = null;
    for (0..10) |rows| try testing.expect(!gdnVerifyFoldFor(@intCast(rows)));
    gdn_verify_fold_override = true;
    for (0..10) |rows| try testing.expectEqual(rows >= 2 and rows <= gdn_decode.MAX_SEQ, gdnVerifyFoldFor(@intCast(rows)));
    gdn_verify_fold_override = false;
    try testing.expect(!gdnVerifyFoldFor(2));
}

test "conv1dWithCache tail drops the prefill chunk parent" {
    try mlx.requireGpu();
    const t = std.testing;
    const batch: c_int = 1;
    const seq: c_int = 4096;
    const cdim: c_int = 256;
    const kernel: c_int = 4;
    const delta = try conv1dTailRetentionDelta(batch, seq, cdim, kernel);
    const chunk: usize = @as(usize, @intCast(batch)) * @as(usize, @intCast(seq)) * @as(usize, @intCast(cdim)) * 2;
    if (delta >= 64 * 1024) std.debug.print("retention delta={d} chunk={d}\n", .{ delta, chunk });
    try t.expect(delta < 64 * 1024);
}

// Bar: same as above with a strided batch-2 parent.
test "conv1dWithCache tail drops a batch-2 strided prefill parent" {
    try mlx.requireGpu();
    const t = std.testing;
    const batch: c_int = 2;
    const seq: c_int = 4096;
    const cdim: c_int = 256;
    const kernel: c_int = 4;
    const delta = try conv1dTailRetentionDelta(batch, seq, cdim, kernel);
    const chunk: usize = @as(usize, @intCast(batch)) * @as(usize, @intCast(seq)) * @as(usize, @intCast(cdim)) * 2;
    if (delta >= 64 * 1024) std.debug.print("retention delta={d} chunk={d}\n", .{ delta, chunk });
    try t.expect(delta < 64 * 1024);
}

test "conv1dWithCache compact conv_state is bit-identical on and off" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const kernel: c_int = 4;
    const cdim: c_int = 32;
    const cases = [_][2]c_int{
        .{ 1, 1 },
        .{ 1, 5 },
        .{ 1, 4096 },
        .{ 2, 1 },
        .{ 2, 5 },
        .{ 2, 4096 },
    };
    for (cases) |c| {
        const batch = c[0];
        const seq = c[1];
        const off = try conv1dBitCopy(batch, seq, cdim, kernel, false, s);
        defer {
            _ = mlx.mlx_array_free(off.out);
            _ = mlx.mlx_array_free(off.conv_state);
        }
        const on = try conv1dBitCopy(batch, seq, cdim, kernel, true, s);
        defer {
            _ = mlx.mlx_array_free(on.out);
            _ = mlx.mlx_array_free(on.conv_state);
        }
        try conv1dExpectBitEqual(off.out, on.out, s);
        try conv1dExpectBitEqual(off.conv_state, on.conv_state, s);
    }
}

// Bar: below the chunk bar the tail stays a view (no copy kernel per decode step).
test "conv1dWithCache decode width does not copy the tail" {
    try mlx.requireGpu();
    const t = std.testing;
    const s = mlx.gpuStream();
    const saved = ssm_cache.compact_conv_state_override;
    defer ssm_cache.compact_conv_state_override = saved;
    ssm_cache.compact_conv_state_override = true;
    ssm_cache.compact_conv_state_copy_count = 0;
    const on = try conv1dBitCopy(1, 1, 32, 4, true, s);
    defer {
        _ = mlx.mlx_array_free(on.out);
        _ = mlx.mlx_array_free(on.conv_state);
    }
    try t.expectEqual(@as(u64, 0), ssm_cache.compact_conv_state_copy_count);
    const off = try conv1dBitCopy(1, 1, 32, 4, false, s);
    defer {
        _ = mlx.mlx_array_free(off.out);
        _ = mlx.mlx_array_free(off.conv_state);
    }
    try conv1dExpectBitEqual(on.out, off.out, s);
    try conv1dExpectBitEqual(on.conv_state, off.conv_state, s);
}

// Bar: the compacted state prepended to the next chunk gives byte-equal results.
test "conv1dWithCache compact conv_state is bit-identical across two chunks" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const off = try conv1dTwoChunk(1, 64, 64, 32, 4, false, s);
    defer {
        _ = mlx.mlx_array_free(off.out);
        _ = mlx.mlx_array_free(off.conv_state);
    }
    const on = try conv1dTwoChunk(1, 64, 64, 32, 4, true, s);
    defer {
        _ = mlx.mlx_array_free(on.out);
        _ = mlx.mlx_array_free(on.conv_state);
    }
    try conv1dExpectBitEqual(off.out, on.out, s);
    try conv1dExpectBitEqual(off.conv_state, on.conv_state, s);
}

fn checkQuantPairEvaluated(want: PreQuantActivation, got: PreQuantActivation) !void {
    const wq = switch (want) {
        .affine => |a| a.xq,
        .fp8 => |f| f.xq,
    };
    const ws = switch (want) {
        .affine => |a| a.xs,
        .fp8 => |f| f.xs,
    };
    const gq = switch (got) {
        .affine => |a| a.xq,
        .fp8 => |f| f.xq,
    };
    const gs = switch (got) {
        .affine => |a| a.xs,
        .fp8 => |f| f.xs,
    };
    const nq = mlx.mlx_array_size(wq);
    try testing.expectEqualSlices(u8, mlx.mlx_array_data_uint8(wq).?[0..nq], mlx.mlx_array_data_uint8(gq).?[0..nq]);
    const ns = mlx.mlx_array_size(ws);
    const wsd = mlx.mlx_array_data_float32(ws).?[0..ns];
    const gsd = mlx.mlx_array_data_float32(gs).?[0..ns];
    for (wsd, gsd) |a, b| {
        if (std.math.isNan(a)) {
            try testing.expect(std.math.isNan(b));
        } else {
            try testing.expectEqual(@as(u32, @bitCast(a)), @as(u32, @bitCast(b)));
        }
    }
}

test "GDN norm-gate -> int8: bit-exact parity across affine/fp8/mxfp8, swish/sigmoid, batch 1..2, tiny/NaN/Inf, MLX and Cooler" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;

    const streams = [_]mlx.mlx_stream{ mlx.gpuStream(), mlx.engine.stream() };
    const plans = [_]PreQuantPlan{ .affine_g64, .affine_g128, .fp8_block_g128, .mxfp8_g32 };
    var prng = std.Random.DefaultPrng.init(0x6D41_8E01);
    const rnd = prng.random();

    for (streams) |s| {
        const eps_arr = try mlx.newFloat(1e-6);
        defer _ = mlx.mlx_array_free(eps_arr);

        for ([_][3]c_int{ .{ 1, 19, 4 }, .{ 2, 17, 3 } }) |geo| {
            const batch = geo[0];
            const seq = geo[1];
            const hv = geo[2];
            const dv: c_int = 128;
            const k = hv * dv;
            const z_stride = k + 64;
            const z_off: c_int = 32;

            const ny: usize = @intCast(batch * seq * hv * dv);
            const nz: usize = @intCast(batch * seq * z_stride);
            const y_bits = try testing.allocator.alloc(u16, ny);
            defer testing.allocator.free(y_bits);
            const z_bits = try testing.allocator.alloc(u16, nz);
            defer testing.allocator.free(z_bits);
            for (y_bits) |*v| v.* = @truncate(@as(u32, @bitCast((rnd.float(f32) - 0.5) * 3.0)) >> 16);
            for (z_bits) |*v| v.* = @truncate(@as(u32, @bitCast((rnd.float(f32) - 0.5) * 6.0)) >> 16);
            // Row 0 head 0: subnormal/tiny values exercising `tiny_grp` negative-scale quantization.
            for (0..@as(usize, @intCast(dv))) |i| {
                y_bits[i] = 0x0001 + @as(u16, @intCast(i % 15));
                z_bits[@as(usize, @intCast(z_off)) + i] = 0xC180; // -16.0 -> tiny sigmoid
            }
            // Row 1 head 0: NaN; Row 2 head 0: +Inf / -Inf.
            y_bits[@as(usize, @intCast(k)) + 3] = 0x7FC0;
            y_bits[@as(usize, @intCast(2 * k)) + 5] = 0x7F80;
            y_bits[@as(usize, @intCast(2 * k)) + 9] = 0xFF80;

            const y_h = try mlx.newData(y_bits.ptr, &[_]c_int{ batch, seq, hv, dv }, .bfloat16);
            defer _ = mlx.mlx_array_free(y_h);
            var y = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(y);
            try mlx.check(mlx.mlx_contiguous(&y, y_h, false, s));
            const z_h = try mlx.newData(z_bits.ptr, &[_]c_int{ batch, seq, z_stride }, .bfloat16);
            defer _ = mlx.mlx_array_free(z_h);
            var z = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(z);
            try mlx.check(mlx.mlx_contiguous(&z, z_h, false, s));
            const norm_w = try attn256RandBf16(rnd, &.{dv}, s);
            defer _ = mlx.mlx_array_free(norm_w);
            try mlx.check(mlx.mlx_array_eval(y));
            try mlx.check(mlx.mlx_array_eval(z));

            const Pair = struct { want: PreQuantActivation, got: PreQuantActivation };
            var pairs: [2 * plans.len]Pair = undefined;
            var n_pairs: usize = 0;
            defer for (pairs[0..n_pairs]) |p| {
                p.want.deinit();
                p.got.deinit();
            };
            const eval_vec = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(eval_vec);

            for ([_]bool{ false, true }) |swish| {
                const flat_ref = (try gdnNormGateFused(s, y, z, z_off, z_stride, norm_w, eps_arr, swish, hv, dv, batch, seq)) orelse return error.FusedDeclined;
                defer _ = mlx.mlx_array_free(flat_ref);
                for (plans) |plan| {
                    const want: PreQuantActivation = switch (plan) {
                        .affine_g64 => .{ .affine = (try affine_int8.quantizeRows(s, flat_ref, 64, false)) orelse return error.TestUnexpectedResult },
                        .affine_g128 => .{ .affine = (try affine_int8.quantizeRows(s, flat_ref, 128, false)) orelse return error.TestUnexpectedResult },
                        .fp8_block_g128 => blk_ref: {
                            var flat2 = mlx.mlx_array_new();
                            defer _ = mlx.mlx_array_free(flat2);
                            try mlx.check(mlx.mlx_reshape(&flat2, flat_ref, &[_]c_int{ batch * seq, k }, 2, s));
                            break :blk_ref .{ .fp8 = (try fp8_int8.quantizeRowsGs(s, flat2, false, 128)) orelse return error.TestUnexpectedResult };
                        },
                        .mxfp8_g32 => blk_ref: {
                            var flat2 = mlx.mlx_array_new();
                            defer _ = mlx.mlx_array_free(flat2);
                            try mlx.check(mlx.mlx_reshape(&flat2, flat_ref, &[_]c_int{ batch * seq, k }, 2, s));
                            break :blk_ref .{ .fp8 = (try fp8_int8.quantizeRowsGs(s, flat2, false, 32)) orelse return error.TestUnexpectedResult };
                        },
                        .none => unreachable,
                    };
                    errdefer want.deinit();

                    const calls_before = gdn_normgate_int8_calls;
                    const got = (try gdnNormGatePreQuant(s, y, z, z_off, z_stride, norm_w, eps_arr, swish, hv, dv, batch, seq, plan)) orelse return error.TestUnexpectedResult;
                    errdefer got.deinit();
                    try testing.expectEqual(calls_before + 1, gdn_normgate_int8_calls);
                    const wq = switch (want) {
                        .affine => |a| a.xq,
                        .fp8 => |f| f.xq,
                    };
                    const ws = switch (want) {
                        .affine => |a| a.xs,
                        .fp8 => |f| f.xs,
                    };
                    const gq = switch (got) {
                        .affine => |a| a.xq,
                        .fp8 => |f| f.xq,
                    };
                    const gs = switch (got) {
                        .affine => |a| a.xs,
                        .fp8 => |f| f.xs,
                    };
                    try testing.expectEqualSlices(c_int, mlx.getShape(wq), mlx.getShape(gq));
                    try testing.expectEqualSlices(c_int, mlx.getShape(ws), mlx.getShape(gs));
                    _ = mlx.mlx_vector_array_append_value(eval_vec, wq);
                    _ = mlx.mlx_vector_array_append_value(eval_vec, gq);
                    _ = mlx.mlx_vector_array_append_value(eval_vec, ws);
                    _ = mlx.mlx_vector_array_append_value(eval_vec, gs);
                    pairs[n_pairs] = .{ .want = want, .got = got };
                    n_pairs += 1;
                }
            }
            try mlx.check(mlx.mlx_eval(eval_vec));
            _ = mlx.mlx_synchronize(s);
            for (pairs[0..n_pairs]) |p| try checkQuantPairEvaluated(p.want, p.got);
            // Guard checks: invalid dv, plan=.none, and non-NAX fallback all decline cleanly.
            try testing.expect((try gdnNormGatePreQuant(s, y, z, z_off, z_stride, norm_w, eps_arr, false, hv, 64, batch, seq, .affine_g64)) == null);
            try testing.expect((try gdnNormGatePreQuant(s, y, z, z_off, z_stride, norm_w, eps_arr, false, hv, dv, batch, seq, .none)) == null);
            {
                const no_nax = sushi_trellis.device.forceMatrix(false);
                defer no_nax.end();
                try testing.expect((try gdnNormGatePreQuant(s, y, z, z_off, z_stride, norm_w, eps_arr, false, hv, dv, batch, seq, .affine_g64)) == null);
            }
        }
    }
}

test "M-10: runGdnPrework frees all 6 fused prework arrays on spec-capture and fixed-ring error paths" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    gdn_prefill_fused_override = true;
    defer gdn_prefill_fused_override = null;
    gdn_prework_override = true;
    defer gdn_prework_override = null;
    gdn_decode_fused_override = true;
    defer gdn_decode_fused_override = null;

    var cache = try KVCache.init(testing.allocator, 0);
    defer cache.deinit();
    var xfm = std.mem.zeroInit(Trunk, .{ .s = s, .allocator = testing.allocator, .cache = cache });
    xfm.config = std.mem.zeroes(model.ModelConfig);
    xfm.config.linear_num_key_heads = 2;
    xfm.config.linear_num_value_heads = 4;
    xfm.config.linear_key_head_dim = 128;
    xfm.config.linear_value_head_dim = 128;
    xfm.config.linear_conv_kernel_dim = 4;
    xfm.config.rms_norm_eps = 1e-6;

    const hk: c_int = 2;
    const hv: c_int = 4;
    const dk: c_int = 128;
    const dv: c_int = 128;
    const key_dim: c_int = hk * dk;
    const value_dim: c_int = hv * dv;
    const c_dim: c_int = key_dim * 2 + value_dim;
    const seq: c_int = 3;
    const dims: GdnStageDims = .{
        .num_k_heads = hk,
        .num_v_heads = hv,
        .dk = dk,
        .dv = dv,
        .key_dim = key_dim,
        .value_dim = value_dim,
        .conv_dim = c_dim,
        .kernel = 4,
        .batch = 1,
        .seq_len = seq,
        .is_prefill = false,
        .skip_output = false,
    };

    var prng = std.Random.DefaultPrng.init(0x410A);
    const rnd = prng.random();
    const q_scale = try bf16Scalar(1.0 / 128.0, s);
    defer _ = mlx.mlx_array_free(q_scale);
    const k_scale = try bf16Scalar(@sqrt(1.0 / 128.0), s);
    defer _ = mlx.mlx_array_free(k_scale);
    const hv_shape = [_]c_int{hv};
    const A_log = try attn256RandBf16(rnd, &hv_shape, s);
    defer _ = mlx.mlx_array_free(A_log);
    const dt_bias = try attn256RandBf16(rnd, &hv_shape, s);
    defer _ = mlx.mlx_array_free(dt_bias);
    const w_shape = [_]c_int{ c_dim, 4, 1 };
    const conv_w = try attn256RandBf16(rnd, &w_shape, s);
    defer _ = mlx.mlx_array_free(conv_w);
    try mlx.check(mlx.mlx_array_eval(A_log));
    try mlx.check(mlx.mlx_array_eval(dt_bias));
    try mlx.check(mlx.mlx_array_eval(conv_w));

    var la: LinearAttnWeights = undefined;
    la.A_log = A_log;
    la.dt_bias = dt_bias;
    la.conv1d_w = conv_w;

    // Warm up one-time fused kernel + config cache before snapshotting active memory.
    {
        const qkv = try attn256RandBf16(rnd, &.{ 1, seq, c_dim }, s);
        defer _ = mlx.mlx_array_free(qkv);
        const a_in = try attn256RandBf16(rnd, &.{ 1, seq, hv }, s);
        defer _ = mlx.mlx_array_free(a_in);
        const b_in = try attn256RandBf16(rnd, &.{ 1, seq, hv }, s);
        defer _ = mlx.mlx_array_free(b_in);
        var ssm: SSMCacheEntry = .{
            .conv_state = try attn256RandBf16(rnd, &.{ 1, 3, c_dim }, s),
            .ssm_state = .{ .ctx = null },
            .initialized = true,
        };
        defer {
            if (ssm.conv_state.ctx != null) _ = mlx.mlx_array_free(ssm.conv_state);
            ssm_cache.ssmFreeSpecCapture(&ssm);
        }
        const proj = GdnProjected{ .qkv = qkv, .a = a_in, .b = b_in };
        var pre = try runGdnPrework(&xfm, &la, &ssm, 0, dims, &proj, q_scale, k_scale);
        pre.deinit();
    }
    try mlx.check(mlx.mlx_synchronize(s));
    var before: usize = 0;
    try mlx.check(mlx.mlx_get_active_memory(&before));

    // Sweep every MLX op inside runGdnPrework with spec_capture_ssm=true so faults hit BOTH
    // gdnPreworkFused and post-prework spec-capture concat/store while all 6 prework arrays are live.
    xfm.spec_capture_ssm = true;
    var fired_count: usize = 0;
    var k: usize = 1;
    while (k <= 8) : (k += 1) {
        {
            const qkv = try attn256RandBf16(rnd, &.{ 1, seq, c_dim }, s);
            defer _ = mlx.mlx_array_free(qkv);
            const a_in = try attn256RandBf16(rnd, &.{ 1, seq, hv }, s);
            defer _ = mlx.mlx_array_free(a_in);
            const b_in = try attn256RandBf16(rnd, &.{ 1, seq, hv }, s);
            defer _ = mlx.mlx_array_free(b_in);
            var ssm: SSMCacheEntry = .{
                .conv_state = try attn256RandBf16(rnd, &.{ 1, 3, c_dim }, s),
                .ssm_state = .{ .ctx = null },
                .initialized = true,
            };
            defer {
                if (ssm.conv_state.ctx != null) _ = mlx.mlx_array_free(ssm.conv_state);
                ssm_cache.ssmFreeSpecCapture(&ssm);
            }
            try mlx.check(mlx.mlx_array_eval(qkv));
            try mlx.check(mlx.mlx_array_eval(a_in));
            try mlx.check(mlx.mlx_array_eval(b_in));
            try mlx.check(mlx.mlx_array_eval(ssm.conv_state));
            const proj = GdnProjected{ .qkv = qkv, .a = a_in, .b = b_in };

            mlx.fault.arm(k);
            defer mlx.fault.disarm();
            const r = runGdnPrework(&xfm, &la, &ssm, 0, dims, &proj, q_scale, k_scale);
            const fired = mlx.fault.didFire();
            mlx.fault.disarm();
            var err_msg: [256]u8 = undefined;
            _ = mlx.takeError(&err_msg);
            if (!fired) {
                if (r) |pre_ok| {
                    var tmp = pre_ok;
                    tmp.deinit();
                } else |_| {}
                break;
            }
            fired_count += 1;
            try testing.expect(std.meta.isError(r));
        }
        try mlx.check(mlx.mlx_synchronize(s));
        var after: usize = 0;
        try mlx.check(mlx.mlx_get_active_memory(&after));
        try testing.expectEqual(before, after);
    }
    try testing.expect(fired_count >= 2);

    // Also sweep the fixed-ring `storeConvState` (`conv_fixed != null`) error path after
    // `gdnPreworkFused` allocates all 6 arrays.
    xfm.spec_capture_ssm = false;
    var fixed_fired: usize = 0;
    k = 1;
    while (k <= 12) : (k += 1) {
        {
            const qkv = try attn256RandBf16(rnd, &.{ 1, seq, c_dim }, s);
            defer _ = mlx.mlx_array_free(qkv);
            const a_in = try attn256RandBf16(rnd, &.{ 1, seq, hv }, s);
            defer _ = mlx.mlx_array_free(a_in);
            const b_in = try attn256RandBf16(rnd, &.{ 1, seq, hv }, s);
            defer _ = mlx.mlx_array_free(b_in);
            var ssm: SSMCacheEntry = .{
                .conv_state = try attn256RandBf16(rnd, &.{ 1, 3, c_dim }, s),
                .ssm_state = .{ .ctx = null },
                .initialized = true,
            };
            defer {
                if (ssm.conv_state.ctx != null) _ = mlx.mlx_array_free(ssm.conv_state);
                ssm_cache.ssmFreeFixed(&ssm);
            }
            try fixed_ring.ensureCap(&ssm.conv_fixed[0], 3 * c_dim, .bfloat16, s);
            try fixed_ring.ensureCap(&ssm.conv_fixed[1], 3 * c_dim, .bfloat16, s);
            try mlx.check(mlx.mlx_array_eval(qkv));
            try mlx.check(mlx.mlx_array_eval(a_in));
            try mlx.check(mlx.mlx_array_eval(b_in));
            try mlx.check(mlx.mlx_array_eval(ssm.conv_state));
            const proj = GdnProjected{ .qkv = qkv, .a = a_in, .b = b_in };

            mlx.fault.arm(k);
            defer mlx.fault.disarm();
            const r = runGdnPrework(&xfm, &la, &ssm, 0, dims, &proj, q_scale, k_scale);
            const fired = mlx.fault.didFire();
            mlx.fault.disarm();
            var err_msg: [256]u8 = undefined;
            _ = mlx.takeError(&err_msg);
            if (!fired) {
                if (r) |pre_ok| {
                    var tmp = pre_ok;
                    tmp.deinit();
                } else |_| {}
                break;
            }
            fixed_fired += 1;
            try testing.expect(std.meta.isError(r));
        }
        try mlx.check(mlx.mlx_synchronize(s));
        var after: usize = 0;
        try mlx.check(mlx.mlx_get_active_memory(&after));
        try testing.expectEqual(before, after);
    }
    // Cooler's direct fixed-ring target eliminates the multi-op `storeConvState` copy chain, so
    // `fixed_fired` hits the fused prework launch directly; every fault must still return active
    // memory to `before`.
    try testing.expect(fixed_fired >= 1);
}

test "GDN direct fixed-ring writes eliminate copy_into, preserve snapshots, and match rollback" {
    try mlx.requireGpu();
    const core = @import("../tensor/core.zig");
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const hk: c_int = 1;
    const hv: c_int = 2;
    const dk: c_int = 128;
    const dv: c_int = 128;
    const key_dim: c_int = hk * dk;
    const value_dim: c_int = hv * dv;
    const c_dim: c_int = key_dim * 2 + value_dim;
    const conv_elems: c_int = 3 * c_dim;
    const ssm_elems: c_int = hv * dv * dk;

    var xfm: Trunk = undefined;
    xfm.allocator = testing.allocator;
    xfm.s = s;
    xfm.spec_capture_ssm = false;
    xfm.config = std.mem.zeroes(model.ModelConfig);
    xfm.config.rms_norm_eps = 1e-6;
    xfm.config.kda_vector_gate = false;
    xfm.config.kda_sigmoid_out_gate = false;
    xfm.config.gdn_state_f32 = true;
    xfm.arch_state = .{};
    defer if (qwen4_state.ofConst(&xfm).gdn_eps) |e| {
        _ = mlx.mlx_array_free(e);
    };

    var prng = std.Random.DefaultPrng.init(0xC091_0001);
    const rnd = prng.random();
    const q_scale = try bf16Scalar(1.0 / 128.0, s);
    defer _ = mlx.mlx_array_free(q_scale);
    const k_scale = try bf16Scalar(@sqrt(1.0 / 128.0), s);
    defer _ = mlx.mlx_array_free(k_scale);

    var la: LinearAttnWeights = undefined;
    la.A_log = try attn256RandBf16(rnd, &.{hv}, s);
    defer _ = mlx.mlx_array_free(la.A_log);
    la.dt_bias = try attn256RandBf16(rnd, &.{hv}, s);
    defer _ = mlx.mlx_array_free(la.dt_bias);
    la.conv1d_w = try attn256RandBf16(rnd, &.{ c_dim, 4, 1 }, s);
    defer _ = mlx.mlx_array_free(la.conv1d_w);
    la.norm_w = try attn256RandBf16(rnd, &.{dv}, s);
    defer _ = mlx.mlx_array_free(la.norm_w);

    const init_conv = try attn256RandBf16(rnd, &.{ 1, 3, c_dim }, s);
    defer _ = mlx.mlx_array_free(init_conv);
    const init_ssm_bf = try attn256RandBf16(rnd, &.{ 1, hv, dv, dk }, s);
    defer _ = mlx.mlx_array_free(init_ssm_bf);
    var init_ssm = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(init_ssm);
    try mlx.check(mlx.mlx_astype(&init_ssm, init_ssm_bf, .float32, s));

    // Helper: count `sushi_ops_copy_into_*` dispatches in the Cooler kernel profile.
    const countCopyInto = struct {
        fn f() u64 {
            var total: u64 = 0;
            for (core.kernelProfile()) |k| {
                if (std.mem.indexOf(u8, k.name, "sushi_ops_copy_into_") != null) total += k.dispatches;
            }
            return total;
        }
    }.f;

    const makeFixedSsm = struct {
        fn f(conv0: mlx.mlx_array, ssm0: mlx.mlx_array, ce: c_int, se: c_int, max_v: c_int, st: mlx.mlx_stream) !SSMCacheEntry {
            var e: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
            errdefer {
                if (e.conv_state.ctx != null) _ = mlx.mlx_array_free(e.conv_state);
                if (e.ssm_state.ctx != null) _ = mlx.mlx_array_free(e.ssm_state);
                ssm_cache.ssmFreeSpecCapture(&e);
                ssm_cache.ssmFreeFixed(&e);
            }
            try fixed_ring.ensureSlice(&e.conv_fixed, ce, .bfloat16, st);
            try fixed_ring.ensureSlice(&e.ssm_fixed, se, .float32, st);
            try fixed_ring.ensureCap(&e.spec_conv_fixed, (3 + max_v) * @divExact(ce, 3), .bfloat16, st);
            e.conv_state = try fixed_ring.storeFixedPair(&e.conv_fixed, &e.conv_turn, conv0, ce, st);
            e.ssm_state = try fixed_ring.storeFixedPair(&e.ssm_fixed, &e.ssm_turn, ssm0, se, st);
            return e;
        }
    }.f;

    var ssm_dir = try makeFixedSsm(init_conv, init_ssm, conv_elems, ssm_elems, 4, s);
    defer {
        if (ssm_dir.conv_state.ctx != null) _ = mlx.mlx_array_free(ssm_dir.conv_state);
        if (ssm_dir.ssm_state.ctx != null) _ = mlx.mlx_array_free(ssm_dir.ssm_state);
        ssm_cache.ssmFreeSpecCapture(&ssm_dir);
        ssm_cache.ssmFreeFixed(&ssm_dir);
    }
    var ssm_ref: SSMCacheEntry = .{
        .conv_state = mlx.mlx_array_new(),
        .ssm_state = mlx.mlx_array_new(),
        .initialized = true,
    };
    defer {
        if (ssm_ref.conv_state.ctx != null) _ = mlx.mlx_array_free(ssm_ref.conv_state);
        if (ssm_ref.ssm_state.ctx != null) _ = mlx.mlx_array_free(ssm_ref.ssm_state);
        ssm_cache.ssmFreeSpecCapture(&ssm_ref);
    }
    try mlx.check(mlx.mlx_array_set(&ssm_ref.conv_state, init_conv));
    try mlx.check(mlx.mlx_array_set(&ssm_ref.ssm_state, init_ssm));

    const dims1 = GdnStageDims{
        .num_k_heads = hk,
        .num_v_heads = hv,
        .dk = dk,
        .dv = dv,
        .key_dim = key_dim,
        .value_dim = value_dim,
        .conv_dim = c_dim,
        .kernel = 4,
        .batch = 1,
        .seq_len = 1,
        .is_prefill = false,
        .skip_output = true,
    };

    // Warm one decode step first so probeFoldKernel runs outside the profile window.
    {
        const qkv = try attn256RandBf16(rnd, &.{ 1, 1, c_dim }, s);
        defer _ = mlx.mlx_array_free(qkv);
        const z = try attn256RandBf16(rnd, &.{ 1, 1, value_dim }, s);
        defer _ = mlx.mlx_array_free(z);
        const a = try attn256RandBf16(rnd, &.{ 1, 1, hv }, s);
        defer _ = mlx.mlx_array_free(a);
        const b = try attn256RandBf16(rnd, &.{ 1, 1, hv }, s);
        defer _ = mlx.mlx_array_free(b);
        const proj = GdnProjected{ .qkv = qkv, .z = z, .a = a, .b = b };
        const y_dir = (try tryGdnDecodeRecur(&xfm, &la, &ssm_dir, dims1, &proj, q_scale, k_scale, null)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(y_dir);
        const y_ref = (try tryGdnDecodeRecur(&xfm, &la, &ssm_ref, dims1, &proj, q_scale, k_scale, null)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(y_ref);
        try testing.expect(try test_support.qsaArraysAllEqual(y_ref, y_dir, s));
    }

    // Subtest A: 4 decode steps ping-pong conv_fixed/ssm_fixed with ZERO copy_into dispatches.
    const old_prof = core.testPtrs().kernel_prof_hook.*;
    core.testPtrs().kernel_prof_hook.* = true;
    defer core.testPtrs().kernel_prof_hook.* = old_prof;
    try mlx.check(mlx.mlx_synchronize(s));
    core.resetKernelProfile();

    for (0..4) |_| {
        const prev_conv_turn = ssm_dir.conv_turn;
        const prev_ssm_turn = ssm_dir.ssm_turn;
        const qkv = try attn256RandBf16(rnd, &.{ 1, 1, c_dim }, s);
        defer _ = mlx.mlx_array_free(qkv);
        const z = try attn256RandBf16(rnd, &.{ 1, 1, value_dim }, s);
        defer _ = mlx.mlx_array_free(z);
        const a = try attn256RandBf16(rnd, &.{ 1, 1, hv }, s);
        defer _ = mlx.mlx_array_free(a);
        const b = try attn256RandBf16(rnd, &.{ 1, 1, hv }, s);
        defer _ = mlx.mlx_array_free(b);
        const proj = GdnProjected{ .qkv = qkv, .z = z, .a = a, .b = b };

        const y_dir = (try tryGdnDecodeRecur(&xfm, &la, &ssm_dir, dims1, &proj, q_scale, k_scale, null)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(y_dir);
        try testing.expectEqual(prev_conv_turn ^ 1, ssm_dir.conv_turn);
        try testing.expectEqual(prev_ssm_turn ^ 1, ssm_dir.ssm_turn);
        try testing.expectEqual(mlx.engine.storeKey(ssm_dir.conv_fixed[prev_conv_turn].?), mlx.engine.storeKey(ssm_dir.conv_state));
        try testing.expectEqual(mlx.engine.storeKey(ssm_dir.ssm_fixed[prev_ssm_turn].?), mlx.engine.storeKey(ssm_dir.ssm_state));

        const y_ref = (try tryGdnDecodeRecur(&xfm, &la, &ssm_ref, dims1, &proj, q_scale, k_scale, null)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(y_ref);
        try testing.expect(try test_support.qsaArraysAllEqual(y_ref, y_dir, s));
        try testing.expect(try test_support.qsaArraysAllEqual(ssm_ref.conv_state, ssm_dir.conv_state, s));
        try testing.expect(try test_support.qsaArraysAllEqual(ssm_ref.ssm_state, ssm_dir.ssm_state, s));
    }
    try mlx.check(mlx.mlx_synchronize(s));
    try testing.expectEqual(@as(u64, 0), countCopyInto());

    // Subtest B: Snapshot safety — holding an external view on the spare ring slot MUST NOT be
    // overwritten and MUST fall back cleanly without FixedBlocksHeld.
    {
        const spare_idx = ssm_dir.ssm_turn;
        var snap_live = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(snap_live);
        try mlx.check(mlx.mlx_array_set(&snap_live, ssm_dir.ssm_fixed[spare_idx].?));
        var snap_copy = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(snap_copy);
        try mlx.check(mlx.mlx_copy(&snap_copy, snap_live, s));
        try mlx.check(mlx.mlx_array_eval(snap_copy));

        const qkv = try attn256RandBf16(rnd, &.{ 1, 1, c_dim }, s);
        defer _ = mlx.mlx_array_free(qkv);
        const z = try attn256RandBf16(rnd, &.{ 1, 1, value_dim }, s);
        defer _ = mlx.mlx_array_free(z);
        const a = try attn256RandBf16(rnd, &.{ 1, 1, hv }, s);
        defer _ = mlx.mlx_array_free(a);
        const b = try attn256RandBf16(rnd, &.{ 1, 1, hv }, s);
        defer _ = mlx.mlx_array_free(b);
        const proj = GdnProjected{ .qkv = qkv, .z = z, .a = a, .b = b };

        const y_dir = (try tryGdnDecodeRecur(&xfm, &la, &ssm_dir, dims1, &proj, q_scale, k_scale, null)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(y_dir);
        const y_ref = (try tryGdnDecodeRecur(&xfm, &la, &ssm_ref, dims1, &proj, q_scale, k_scale, null)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(y_ref);
        try testing.expect(try test_support.qsaArraysAllEqual(y_ref, y_dir, s));
        try testing.expect(try test_support.qsaArraysAllEqual(ssm_ref.ssm_state, ssm_dir.ssm_state, s));
        // Snapshot bytes in `spare_idx` must be completely untouched.
        try testing.expect(try test_support.qsaArraysAllEqual(snap_copy, snap_live, s));
    }

    // Subtest C: MTP verify nocap (S=4) with direct ring writes + partial-accept rollback parity.
    {
        const seq_v: c_int = 4;
        const qkv_v = try attn256RandBf16(rnd, &.{ 1, seq_v, c_dim }, s);
        defer _ = mlx.mlx_array_free(qkv_v);
        const z_v = try attn256RandBf16(rnd, &.{ 1, seq_v, value_dim }, s);
        defer _ = mlx.mlx_array_free(z_v);
        const a_v = try attn256RandBf16(rnd, &.{ 1, seq_v, hv }, s);
        defer _ = mlx.mlx_array_free(a_v);
        const b_v = try attn256RandBf16(rnd, &.{ 1, seq_v, hv }, s);
        defer _ = mlx.mlx_array_free(b_v);

        // First warm verify nocap probe on a throwaway entry so profile measures steady-state.
        var warm_ssm = try makeFixedSsm(ssm_dir.conv_state, ssm_dir.ssm_state, conv_elems, ssm_elems, seq_v, s);
        defer {
            if (warm_ssm.conv_state.ctx != null) _ = mlx.mlx_array_free(warm_ssm.conv_state);
            if (warm_ssm.ssm_state.ctx != null) _ = mlx.mlx_array_free(warm_ssm.ssm_state);
            ssm_cache.ssmFreeSpecCapture(&warm_ssm);
            ssm_cache.ssmFreeFixed(&warm_ssm);
        }
        var dims_v = dims1;
        dims_v.seq_len = seq_v;
        const proj_v = GdnProjected{ .qkv = qkv_v, .z = z_v, .a = a_v, .b = b_v };
        xfm.spec_capture_ssm = true;
        defer xfm.spec_capture_ssm = false;
        const y_warm = (try tryGdnDecodeRecur(&xfm, &la, &warm_ssm, dims_v, &proj_v, q_scale, k_scale, null)) orelse return error.TestUnexpectedResult;
        _ = mlx.mlx_array_free(y_warm);

        try mlx.check(mlx.mlx_synchronize(s));
        core.resetKernelProfile();
        const y_v = (try tryGdnDecodeRecur(&xfm, &la, &ssm_dir, dims_v, &proj_v, q_scale, k_scale, null)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(y_v);
        try mlx.check(mlx.mlx_synchronize(s));
        try testing.expectEqual(@as(u64, 0), countCopyInto());
        try testing.expectEqual(mlx.engine.storeKey(ssm_dir.spec_conv_fixed.?), mlx.engine.storeKey(ssm_dir.spec_conv_input));

        // Rollback after 1 accepted draft (2 tokens kept) must match 2 serial decode steps bit-for-bit.
        try ssm_cache.ssmRollbackFromCapture(&ssm_dir, 1, @intCast(seq_v), s);
        ssm_cache.ssmFreeSpecCapture(&ssm_dir);
        xfm.spec_capture_ssm = false;
        for (0..2) |tok| {
            const t_c: c_int = @intCast(tok);
            var q1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q1);
            var z1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(z1);
            var a1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(a1);
            var b1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(b1);
            try mlx.check(mlx.mlx_slice(&q1, qkv_v, &.{ 0, t_c, 0 }, 3, &.{ 1, t_c + 1, c_dim }, 3, &.{ 1, 1, 1 }, 3, s));
            try mlx.check(mlx.mlx_slice(&z1, z_v, &.{ 0, t_c, 0 }, 3, &.{ 1, t_c + 1, value_dim }, 3, &.{ 1, 1, 1 }, 3, s));
            try mlx.check(mlx.mlx_slice(&a1, a_v, &.{ 0, t_c, 0 }, 3, &.{ 1, t_c + 1, hv }, 3, &.{ 1, 1, 1 }, 3, s));
            try mlx.check(mlx.mlx_slice(&b1, b_v, &.{ 0, t_c, 0 }, 3, &.{ 1, t_c + 1, hv }, 3, &.{ 1, 1, 1 }, 3, s));
            const p1 = GdnProjected{ .qkv = q1, .z = z1, .a = a1, .b = b1 };
            const yr = (try tryGdnDecodeRecur(&xfm, &la, &ssm_ref, dims1, &p1, q_scale, k_scale, null)) orelse return error.TestUnexpectedResult;
            _ = mlx.mlx_array_free(yr);
        }
        try testing.expect(try test_support.qsaArraysAllEqual(ssm_ref.conv_state, ssm_dir.conv_state, s));
        try testing.expect(try test_support.qsaArraysAllEqual(ssm_ref.ssm_state, ssm_dir.ssm_state, s));
    }

    // Subtest D: runGdnPrework + runGdnRecurrence (non-capture prefill) direct ring writes emit ZERO copy_into.
    {
        const seq_p: c_int = 4;
        const qkv_p = try attn256RandBf16(rnd, &.{ 1, seq_p, c_dim }, s);
        defer _ = mlx.mlx_array_free(qkv_p);
        const a_p = try attn256RandBf16(rnd, &.{ 1, seq_p, hv }, s);
        defer _ = mlx.mlx_array_free(a_p);
        const b_p = try attn256RandBf16(rnd, &.{ 1, seq_p, hv }, s);
        defer _ = mlx.mlx_array_free(b_p);
        const proj_p = GdnProjected{ .qkv = qkv_p, .a = a_p, .b = b_p };
        var dims_p = dims1;
        dims_p.seq_len = seq_p;
        dims_p.is_prefill = true;

        try mlx.check(mlx.mlx_synchronize(s));
        core.resetKernelProfile();

        var pre_dir = try runGdnPrework(&xfm, &la, &ssm_dir, 0, dims_p, &proj_p, q_scale, k_scale);
        defer pre_dir.deinit();
        const y_dir = try runGdnRecurrence(&xfm, &ssm_dir, dims_p, &pre_dir, .float32);
        defer _ = mlx.mlx_array_free(y_dir);
        try mlx.check(mlx.mlx_synchronize(s));
        try testing.expectEqual(@as(u64, 0), countCopyInto());

        var pre_ref = try runGdnPrework(&xfm, &la, &ssm_ref, 0, dims_p, &proj_p, q_scale, k_scale);
        defer pre_ref.deinit();
        const y_ref = try runGdnRecurrence(&xfm, &ssm_ref, dims_p, &pre_ref, .float32);
        defer _ = mlx.mlx_array_free(y_ref);
        try testing.expect(try test_support.qsaArraysAllEqual(y_ref, y_dir, s));
        try testing.expect(try test_support.qsaArraysAllEqual(ssm_ref.conv_state, ssm_dir.conv_state, s));
        try testing.expect(try test_support.qsaArraysAllEqual(ssm_ref.ssm_state, ssm_dir.ssm_state, s));
    }
}

test "gdn decode recur + normGate: B=32 and B=64 S=1 match solo B=1 and unfused norm-gate on NAX" {
    try mlx.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const s = mlx.gpuStream();
    var prng = std.Random.DefaultPrng.init(0x64D1);
    const rnd = prng.random();
    const hk: c_int = 4;
    const hv: c_int = 8;
    const dk: c_int = 128;
    const dv: c_int = 128;
    const C: c_int = 2 * hk * dk + hv * dv;
    const cw = try attn256RandBf16(rnd, &.{ C, 4, 1 }, s);
    defer _ = mlx.mlx_array_free(cw);
    const al = try attn256RandBf16(rnd, &.{hv}, s);
    defer _ = mlx.mlx_array_free(al);
    const db = try attn256RandBf16(rnd, &.{hv}, s);
    defer _ = mlx.mlx_array_free(db);
    const nw = try attn256RandBf16(rnd, &.{dv}, s);
    defer _ = mlx.mlx_array_free(nw);
    const qs = try bf16Scalar(1.0 / 128.0, s);
    defer _ = mlx.mlx_array_free(qs);
    const ks = try bf16Scalar(1.0 / @sqrt(128.0), s);
    defer _ = mlx.mlx_array_free(ks);
    const eps = try mlx.newFloat(1e-6);
    defer _ = mlx.mlx_array_free(eps);
    const row0 = struct {
        fn f(st: mlx.mlx_stream, x: mlx.mlx_array, i: c_int) !mlx.mlx_array {
            const sh = mlx.getShape(x);
            var start: [4]c_int = .{ i, 0, 0, 0 };
            var stop: [4]c_int = .{ i + 1, 0, 0, 0 };
            const strides: [4]c_int = .{ 1, 1, 1, 1 };
            for (1..sh.len) |d| stop[d] = sh[d];
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_slice(&out, x, &start, @intCast(sh.len), &stop, @intCast(sh.len), &strides, @intCast(sh.len), st));
            return out;
        }
    }.f;
    for ([_]c_int{ 32, 64 }) |B| {
        const qkv = try attn256RandBf16(rnd, &.{ B, 1, C }, s);
        defer _ = mlx.mlx_array_free(qkv);
        const a_in = try attn256RandBf16(rnd, &.{ B, 1, hv }, s);
        defer _ = mlx.mlx_array_free(a_in);
        const b_in = try attn256RandBf16(rnd, &.{ B, 1, hv }, s);
        defer _ = mlx.mlx_array_free(b_in);
        const cs = try attn256RandBf16(rnd, &.{ B, 3, C }, s);
        defer _ = mlx.mlx_array_free(cs);
        var st = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(st);
        try mlx.check(mlx.mlx_zeros(&st, &.{ B, hv, dv, dk }, 4, .float32, s));
        const z = try attn256RandBf16(rnd, &.{ B, 1, hv * dv }, s);
        defer _ = mlx.mlx_array_free(z);
        const geo = gdn_decode.Geometry{ .hk = hk, .hv = hv, .dk = dk, .dv = dv };
        const bat = (try gdn_decode.step(geo, 1, .{ .qkv = qkv, .a = a_in, .b = b_in, .conv_state = cs, .ssm_state = st, .conv_w = cw, .A_log = al, .dt_bias = db, .q_scale = qs, .k_scale = ks, .gate_dtype = .float32 }, false, s)) orelse return error.GdnRecurDeclined;
        defer bat.deinit();
        const ng = (try gdnNormGateFused(s, bat.y, z, 0, hv * dv, nw, eps, false, hv, dv, B, 1)) orelse return error.GdnNormGateDeclined;
        defer _ = mlx.mlx_array_free(ng);
        for ([_]c_int{ 0, B - 1 }) |row| {
            const q1 = try row0(s, qkv, row);
            defer _ = mlx.mlx_array_free(q1);
            const a1 = try row0(s, a_in, row);
            defer _ = mlx.mlx_array_free(a1);
            const b1 = try row0(s, b_in, row);
            defer _ = mlx.mlx_array_free(b1);
            const cs1 = try row0(s, cs, row);
            defer _ = mlx.mlx_array_free(cs1);
            const st1 = try row0(s, st, row);
            defer _ = mlx.mlx_array_free(st1);
            const z1 = try row0(s, z, row);
            defer _ = mlx.mlx_array_free(z1);
            const solo = (try gdn_decode.step(geo, 1, .{ .qkv = q1, .a = a1, .b = b1, .conv_state = cs1, .ssm_state = st1, .conv_w = cw, .A_log = al, .dt_bias = db, .q_scale = qs, .k_scale = ks, .gate_dtype = .float32 }, false, s)) orelse return error.GdnRecurDeclined;
            defer solo.deinit();
            const by = try row0(s, bat.y, row);
            defer _ = mlx.mlx_array_free(by);
            const bss = try row0(s, bat.ssm_state, row);
            defer _ = mlx.mlx_array_free(bss);
            try testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(solo.y, by, s));
            try testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(solo.ssm_state, bss, s));
            const bc = try row0(s, bat.conv_state, row);
            defer _ = mlx.mlx_array_free(bc);
            try testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(solo.conv_state, bc, s));
            var nrm = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(nrm);
            try mlx.check(mlx.mlx_fast_rms_norm(&nrm, solo.y, nw, 1e-6, s));
            var z4 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(z4);
            try mlx.check(mlx.mlx_reshape(&z4, z1, &.{ 1, 1, hv, dv }, 4, s));
            var sig = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sig);
            try mlx.check(mlx.mlx_sigmoid(&sig, z4, s));
            var gated = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(gated);
            try mlx.check(mlx.mlx_multiply(&gated, nrm, sig, s));
            var ref_ng = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ref_ng);
            try mlx.check(mlx.mlx_reshape(&ref_ng, gated, &.{ 1, 1, hv * dv }, 3, s));
            const got_ng = try row0(s, ng, row);
            defer _ = mlx.mlx_array_free(got_ng);
            try testing.expect((try attn256MaxDiff(got_ng, ref_ng, s)) <= 0.0625);
        }
    }
}

test "qwen4_gdn: getGdnIntScalar enters Cooler stream under planActive without leaking into gdn_seq_scalars" {
    try mlx.requireGpu();
    const core = @import("../tensor/core.zig");
    const plan_api = @import("../tensor/plan/plan_api.zig");

    const s = mlx.engine.stream();
    const off_scope = mlx.engine.makers(false);
    defer off_scope.end();
    const page: u64 = 1 << 20;
    try core.arenaFor(.{ .g = page, .h = page });
    defer core.arenaRelease() catch {};

    const unique_v: c_int = 77_771;
    try testing.expect(gdn_seq_scalars.get(1, unique_v) == null);

    var xfm = @import("../test_support.zig").testTrunk("qwen4_exp");
    xfm.s = s;
    xfm.config.linear_num_key_heads = 2;
    xfm.config.linear_key_head_dim = 16;
    xfm.config.linear_num_value_heads = 2;
    xfm.config.linear_value_head_dim = 16;
    xfm.config.linear_conv_kernel_dim = 4;
    xfm.config.rms_norm_eps = 1e-6;
    defer inline for (.{
        &qwen4_state.of(&xfm).gdn_q_scale,
        &qwen4_state.of(&xfm).gdn_k_scale,
        &qwen4_state.of(&xfm).gdn_ones_w,
        &qwen4_state.of(&xfm).gdn_eps,
        &qwen4_state.of(&xfm).gdn_zero_state,
        &qwen4_state.of(&xfm).gdn_zero_conv,
    }) |slot| {
        if (slot.*) |a| {
            _ = mlx.mlx_array_free(a);
            slot.* = null;
        }
    };

    {
        try core.beginNarrow();
        errdefer core.abortNarrow();
        try testing.expect(plan_api.arenaActive());
        {
            // Called WITHOUT an outer `mlx.engine.enter(s)`: must still allocate on Cooler's arena and stay `.owned`.
            const sc = try getGdnIntScalar(s, unique_v);
            defer if (sc.owned) {
                _ = mlx.mlx_array_free(sc.arr);
            };
            try testing.expect(sc.owned);
            try testing.expect(mlx.engine.isOurs(sc.arr));

            // Uncached prepareSharedConstants refuses under planActive; getGdnEps / getGdnOnesW return owned scratch.
            try expectError(error.CacheFillDry, prepareSharedConstants(&xfm));
            const eps = try getGdnEps(&xfm);
            defer if (eps.owned) {
                _ = mlx.mlx_array_free(eps.arr);
            };
            try testing.expect(eps.owned and mlx.engine.isOurs(eps.arr));
            try testing.expect(qwen4_state.ofConst(&xfm).gdn_eps == null);

            const ones = try getGdnOnesW(&xfm, 16);
            defer if (ones.owned) {
                _ = mlx.mlx_array_free(ones.arr);
            };
            try testing.expect(ones.owned and mlx.engine.isOurs(ones.arr));
            try testing.expect(qwen4_state.ofConst(&xfm).gdn_ones_w == null);
        }
        try core.endNarrow();
    }
    try testing.expect(gdn_seq_scalars.get(1, unique_v) == null);

    // Pre-warming outside the arena populates all constants so prepareSharedConstants is a no-op inside narrow.
    try prepareSharedConstants(&xfm);
    try testing.expect(qwen4_state.ofConst(&xfm).gdn_q_scale != null and qwen4_state.ofConst(&xfm).gdn_k_scale != null);
    {
        try core.beginNarrow();
        errdefer core.abortNarrow();
        try prepareSharedConstants(&xfm);
        try core.endNarrow();
    }
}

test "GDN packed-ab direct_ab ring: hv=32 zero copy_into, 2-round rollback parity, non-sole safety, fault safety" {
    try mlx.requireGpu();
    const core = @import("../tensor/core.zig");
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const hk: c_int = 16;
    const hv: c_int = 32;
    const dk: c_int = 128;
    const dv: c_int = 128;
    const key_dim: c_int = hk * dk;
    const value_dim: c_int = hv * dv;
    const c_dim: c_int = key_dim * 2 + value_dim;
    const conv_elems: c_int = 3 * c_dim;
    const ssm_elems: c_int = hv * dv * dk;
    const seq_v: c_int = 4;

    var xfm: Trunk = undefined;
    xfm.allocator = testing.allocator;
    xfm.s = s;
    xfm.spec_capture_ssm = true;
    xfm.config = std.mem.zeroes(model.ModelConfig);
    xfm.config.rms_norm_eps = 1e-6;
    xfm.config.kda_vector_gate = false;
    xfm.config.kda_sigmoid_out_gate = false;
    xfm.config.gdn_state_f32 = true;
    xfm.arch_state = .{};
    defer if (qwen4_state.ofConst(&xfm).gdn_eps) |e| {
        _ = mlx.mlx_array_free(e);
    };

    var prng = std.Random.DefaultPrng.init(0xAB32_0004);
    const rnd = prng.random();
    const q_scale = try bf16Scalar(1.0 / 128.0, s);
    defer _ = mlx.mlx_array_free(q_scale);
    const k_scale = try bf16Scalar(@sqrt(1.0 / 128.0), s);
    defer _ = mlx.mlx_array_free(k_scale);

    var la: LinearAttnWeights = undefined;
    const a_log_bf = try attn256RandBf16(rnd, &.{hv}, s);
    defer _ = mlx.mlx_array_free(a_log_bf);
    la.A_log = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(la.A_log);
    try mlx.check(mlx.mlx_astype(&la.A_log, a_log_bf, .float32, s));
    la.dt_bias = try attn256RandBf16(rnd, &.{hv}, s);
    defer _ = mlx.mlx_array_free(la.dt_bias);
    la.conv1d_w = try attn256RandBf16(rnd, &.{ c_dim, 4, 1 }, s);
    defer _ = mlx.mlx_array_free(la.conv1d_w);
    la.norm_w = try attn256RandBf16(rnd, &.{dv}, s);
    defer _ = mlx.mlx_array_free(la.norm_w);

    const init_conv = try attn256RandBf16(rnd, &.{ 1, 3, c_dim }, s);
    defer _ = mlx.mlx_array_free(init_conv);
    const init_ssm_bf = try attn256RandBf16(rnd, &.{ 1, hv, dv, dk }, s);
    defer _ = mlx.mlx_array_free(init_ssm_bf);
    var init_ssm = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(init_ssm);
    try mlx.check(mlx.mlx_astype(&init_ssm, init_ssm_bf, .float32, s));

    const countCopyInto = struct {
        fn f() u64 {
            var total: u64 = 0;
            for (core.kernelProfile()) |k| {
                if (std.mem.indexOf(u8, k.name, "sushi_ops_copy_into_") != null) total += k.dispatches;
            }
            return total;
        }
    }.f;

    var ssm_dir: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
    defer {
        if (ssm_dir.conv_state.ctx != null) _ = mlx.mlx_array_free(ssm_dir.conv_state);
        if (ssm_dir.ssm_state.ctx != null) _ = mlx.mlx_array_free(ssm_dir.ssm_state);
        ssm_cache.ssmFreeSpecCapture(&ssm_dir);
        ssm_cache.ssmFreeFixed(&ssm_dir);
    }
    try fixed_ring.ensureSlice(&ssm_dir.conv_fixed, conv_elems, .bfloat16, s);
    try fixed_ring.ensureSlice(&ssm_dir.ssm_fixed, ssm_elems, .float32, s);
    try fixed_ring.ensureCap(&ssm_dir.spec_conv_fixed, (3 + seq_v) * c_dim, .bfloat16, s);
    try fixed_ring.ensureCap(&ssm_dir.spec_ab_fixed, seq_v * 2 * hv, .bfloat16, s);
    ssm_dir.conv_state = try fixed_ring.storeFixedPair(&ssm_dir.conv_fixed, &ssm_dir.conv_turn, init_conv, conv_elems, s);
    ssm_dir.ssm_state = try fixed_ring.storeFixedPair(&ssm_dir.ssm_fixed, &ssm_dir.ssm_turn, init_ssm, ssm_elems, s);

    var ssm_ref: SSMCacheEntry = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = true };
    defer {
        if (ssm_ref.conv_state.ctx != null) _ = mlx.mlx_array_free(ssm_ref.conv_state);
        if (ssm_ref.ssm_state.ctx != null) _ = mlx.mlx_array_free(ssm_ref.ssm_state);
        ssm_cache.ssmFreeSpecCapture(&ssm_ref);
    }
    try mlx.check(mlx.mlx_array_set(&ssm_ref.conv_state, init_conv));
    try mlx.check(mlx.mlx_array_set(&ssm_ref.ssm_state, init_ssm));

    const dims1 = GdnStageDims{
        .num_k_heads = hk,
        .num_v_heads = hv,
        .dk = dk,
        .dv = dv,
        .key_dim = key_dim,
        .value_dim = value_dim,
        .conv_dim = c_dim,
        .kernel = 4,
        .batch = 1,
        .seq_len = 1,
        .is_prefill = false,
        .skip_output = true,
    };
    var dims_v = dims1;
    dims_v.seq_len = seq_v;

    // Warm nocap kernel probe outside profile window.
    {
        const qw = try attn256RandBf16(rnd, &.{ 1, seq_v, c_dim }, s);
        defer _ = mlx.mlx_array_free(qw);
        const zw = try attn256RandBf16(rnd, &.{ 1, seq_v, value_dim }, s);
        defer _ = mlx.mlx_array_free(zw);
        const abw = try attn256RandBf16(rnd, &.{ 1, seq_v, 2 * hv }, s);
        defer _ = mlx.mlx_array_free(abw);
        var warm: SSMCacheEntry = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = true };
        defer {
            if (warm.conv_state.ctx != null) _ = mlx.mlx_array_free(warm.conv_state);
            if (warm.ssm_state.ctx != null) _ = mlx.mlx_array_free(warm.ssm_state);
            ssm_cache.ssmFreeSpecCapture(&warm);
        }
        try mlx.check(mlx.mlx_array_set(&warm.conv_state, init_conv));
        try mlx.check(mlx.mlx_array_set(&warm.ssm_state, init_ssm));
        const pw = GdnProjected{ .qkv = qw, .z = zw, .a = abw, .b = abw, .ab_packed = true };
        const yw = (try tryGdnDecodeRecur(&xfm, &la, &warm, dims_v, &pw, q_scale, k_scale, null)) orelse return error.TestUnexpectedResult;
        _ = mlx.mlx_array_free(yw);
    }

    const old_prof = core.testPtrs().kernel_prof_hook.*;
    core.testPtrs().kernel_prof_hook.* = true;
    defer core.testPtrs().kernel_prof_hook.* = old_prof;

    // 3 consecutive verify rounds (accepted = 0, 2, 3 = verify_len-1) with sentinel-poisoned spec_ab_fixed.
    const sent_val = try mlx.newFloat(-7.5);
    defer _ = mlx.mlx_array_free(sent_val);
    var sent_ab = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(sent_ab);
    try mlx.check(mlx.mlx_full(&sent_ab, &.{ seq_v * 2 * hv, 1 }, 2, sent_val, .bfloat16, s));

    const accepts = [_]u32{ 0, 2, 3 };
    for (accepts) |acc| {
        try fixed_ring.writeFixed(&ssm_dir.spec_ab_fixed, sent_ab, &.{ seq_v * 2 * hv, 1 }, s);
        const qkv_v = try attn256RandBf16(rnd, &.{ 1, seq_v, c_dim }, s);
        defer _ = mlx.mlx_array_free(qkv_v);
        const z_v = try attn256RandBf16(rnd, &.{ 1, seq_v, value_dim }, s);
        defer _ = mlx.mlx_array_free(z_v);
        const ab_v = try attn256RandBf16(rnd, &.{ 1, seq_v, 2 * hv }, s);
        defer _ = mlx.mlx_array_free(ab_v);
        const proj_v = GdnProjected{ .qkv = qkv_v, .z = z_v, .a = ab_v, .b = ab_v, .ab_packed = true };

        try mlx.check(mlx.mlx_synchronize(s));
        core.resetKernelProfile();
        xfm.spec_capture_ssm = true;
        const y_v = (try tryGdnDecodeRecur(&xfm, &la, &ssm_dir, dims_v, &proj_v, q_scale, k_scale, null)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(y_v);
        try mlx.check(mlx.mlx_synchronize(s));
        try testing.expectEqual(@as(u64, 0), countCopyInto());
        const rep = gdn_decode.replaySlot(&ssm_dir.spec_replay);
        try testing.expectEqual(mlx.engine.storeKey(ssm_dir.spec_ab_fixed.?), mlx.engine.storeKey(rep.a));

        // Rollback after `acc` accepted drafts (`acc + 1` tokens kept) must match `acc + 1` serial steps bit-for-bit,
        // and must write directly into `ssm_fixed` & `conv_fixed` with zero `copy_into` dispatches.
        try mlx.check(mlx.mlx_synchronize(s));
        core.resetKernelProfile();
        try ssm_cache.ssmRollbackFromCapture(&ssm_dir, acc, @intCast(seq_v), s);
        try mlx.check(mlx.mlx_synchronize(s));
        try testing.expectEqual(@as(u64, 0), countCopyInto());
        ssm_cache.ssmFreeSpecCapture(&ssm_dir);

        xfm.spec_capture_ssm = false;
        for (0..acc + 1) |tok| {
            const t_c: c_int = @intCast(tok);
            var q1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q1);
            var z1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(z1);
            var ab1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ab1);
            try mlx.check(mlx.mlx_slice(&q1, qkv_v, &.{ 0, t_c, 0 }, 3, &.{ 1, t_c + 1, c_dim }, 3, &.{ 1, 1, 1 }, 3, s));
            try mlx.check(mlx.mlx_slice(&z1, z_v, &.{ 0, t_c, 0 }, 3, &.{ 1, t_c + 1, value_dim }, 3, &.{ 1, 1, 1 }, 3, s));
            try mlx.check(mlx.mlx_slice(&ab1, ab_v, &.{ 0, t_c, 0 }, 3, &.{ 1, t_c + 1, 2 * hv }, 3, &.{ 1, 1, 1 }, 3, s));
            const p1 = GdnProjected{ .qkv = q1, .z = z1, .a = ab1, .b = ab1, .ab_packed = true };
            const yr = (try tryGdnDecodeRecur(&xfm, &la, &ssm_ref, dims1, &p1, q_scale, k_scale, null)) orelse return error.TestUnexpectedResult;
            _ = mlx.mlx_array_free(yr);
        }
        try testing.expect(try test_support.qsaArraysAllEqual(ssm_ref.conv_state, ssm_dir.conv_state, s));
        try testing.expect(try test_support.qsaArraysAllEqual(ssm_ref.ssm_state, ssm_dir.ssm_state, s));
    }

    // Non-sole snapshot safety during direct rollback:
    // (a) Holding an external view on `conv_state` (post-verify slot) leaves the spare `conv_fixed` slot sole:
    //     direct rollback must pick the spare slot, emit zero `copy_into`, leave `snap_conv` bit-intact,
    //     and match serial decode bit-for-bit.
    // (b) Holding an external view on `ssm_state` while `pre_state` holds the other `ssm_fixed` slot leaves
    //     neither `ssm_fixed` slot sole: direct rollback must decline direct write, fall through to
    //     `storeFixedPair` -> `error.FixedBlocksHeld`, and leave `snap_ssm` bit-intact.
    {
        const qkv_v = try attn256RandBf16(rnd, &.{ 1, seq_v, c_dim }, s);
        defer _ = mlx.mlx_array_free(qkv_v);
        const z_v = try attn256RandBf16(rnd, &.{ 1, seq_v, value_dim }, s);
        defer _ = mlx.mlx_array_free(z_v);
        const ab_v = try attn256RandBf16(rnd, &.{ 1, seq_v, 2 * hv }, s);
        defer _ = mlx.mlx_array_free(ab_v);
        const proj_v = GdnProjected{ .qkv = qkv_v, .z = z_v, .a = ab_v, .b = ab_v, .ab_packed = true };

        xfm.spec_capture_ssm = true;
        const y_v = (try tryGdnDecodeRecur(&xfm, &la, &ssm_dir, dims_v, &proj_v, q_scale, k_scale, null)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(y_v);

        // (b) Both ssm_fixed slots held (pre_state + snap_ssm): must fail fast with FixedBlocksHeld without
        //     mutating ssm_state, conv_state, turns, conv_fixed[0..2], rep.pre_state, or snap_ssm.
        {
            var snap_ssm = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(snap_ssm);
            try mlx.check(mlx.mlx_array_set(&snap_ssm, ssm_dir.ssm_state));
            const snap_ssm_copy = try materializedOwnedCopy(s, snap_ssm);
            defer _ = mlx.mlx_array_free(snap_ssm_copy);
            const snap_conv_before = try materializedOwnedCopy(s, ssm_dir.conv_state);
            defer _ = mlx.mlx_array_free(snap_conv_before);
            const snap_cf0 = try materializedOwnedCopy(s, ssm_dir.conv_fixed[0].?);
            defer _ = mlx.mlx_array_free(snap_cf0);
            const snap_cf1 = try materializedOwnedCopy(s, ssm_dir.conv_fixed[1].?);
            defer _ = mlx.mlx_array_free(snap_cf1);
            const rep_b = gdn_decode.replayConst(&ssm_dir.spec_replay).?;
            const snap_pre = try materializedOwnedCopy(s, rep_b.pre_state);
            defer _ = mlx.mlx_array_free(snap_pre);
            const ssm_turn_before = ssm_dir.ssm_turn;
            const conv_turn_before = ssm_dir.conv_turn;

            try expectError(error.FixedBlocksHeld, ssm_cache.ssmRollbackFromCapture(&ssm_dir, 1, @intCast(seq_v), s));
            try testing.expect(ssm_dir.ssm_state.ctx != null);
            try testing.expect(ssm_dir.conv_state.ctx != null);
            try testing.expectEqual(ssm_turn_before, ssm_dir.ssm_turn);
            try testing.expectEqual(conv_turn_before, ssm_dir.conv_turn);
            try testing.expect(try test_support.qsaArraysAllEqual(snap_ssm_copy, snap_ssm, s));
            try testing.expect(try test_support.qsaArraysAllEqual(snap_ssm_copy, ssm_dir.ssm_state, s));
            try testing.expect(try test_support.qsaArraysAllEqual(snap_conv_before, ssm_dir.conv_state, s));
            try testing.expect(try test_support.qsaArraysAllEqual(snap_cf0, ssm_dir.conv_fixed[0].?, s));
            try testing.expect(try test_support.qsaArraysAllEqual(snap_cf1, ssm_dir.conv_fixed[1].?, s));
            try testing.expect(try test_support.qsaArraysAllEqual(snap_pre, rep_b.pre_state, s));
        }

        // (a) Post-verify conv_state held while spare conv_fixed slot is sole: direct rollback succeeds with 0 copy_into.
        var snap_conv = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(snap_conv);
        try mlx.check(mlx.mlx_array_set(&snap_conv, ssm_dir.conv_state));
        const snap_conv_copy = try materializedOwnedCopy(s, snap_conv);
        defer _ = mlx.mlx_array_free(snap_conv_copy);

        try mlx.check(mlx.mlx_synchronize(s));
        core.resetKernelProfile();
        try ssm_cache.ssmRollbackFromCapture(&ssm_dir, 1, @intCast(seq_v), s);
        try mlx.check(mlx.mlx_synchronize(s));
        try testing.expectEqual(@as(u64, 0), countCopyInto());
        ssm_cache.ssmFreeSpecCapture(&ssm_dir);

        try testing.expect(try test_support.qsaArraysAllEqual(snap_conv_copy, snap_conv, s));

        xfm.spec_capture_ssm = false;
        for (0..2) |tok| {
            const t_c: c_int = @intCast(tok);
            var q1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q1);
            var z1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(z1);
            var ab1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ab1);
            try mlx.check(mlx.mlx_slice(&q1, qkv_v, &.{ 0, t_c, 0 }, 3, &.{ 1, t_c + 1, c_dim }, 3, &.{ 1, 1, 1 }, 3, s));
            try mlx.check(mlx.mlx_slice(&z1, z_v, &.{ 0, t_c, 0 }, 3, &.{ 1, t_c + 1, value_dim }, 3, &.{ 1, 1, 1 }, 3, s));
            try mlx.check(mlx.mlx_slice(&ab1, ab_v, &.{ 0, t_c, 0 }, 3, &.{ 1, t_c + 1, 2 * hv }, 3, &.{ 1, 1, 1 }, 3, s));
            const p1 = GdnProjected{ .qkv = q1, .z = z1, .a = ab1, .b = ab1, .ab_packed = true };
            const yr = (try tryGdnDecodeRecur(&xfm, &la, &ssm_ref, dims1, &p1, q_scale, k_scale, null)) orelse return error.TestUnexpectedResult;
            _ = mlx.mlx_array_free(yr);
        }
        try testing.expect(try test_support.qsaArraysAllEqual(ssm_ref.conv_state, ssm_dir.conv_state, s));
        try testing.expect(try test_support.qsaArraysAllEqual(ssm_ref.ssm_state, ssm_dir.ssm_state, s));
    }

    // (c) Holding an external view on the spare/pre-verify `conv_fixed[conv_turn]` slot forces
    //     `pickRollbackRingSlot` onto `conv_turn ^ 1` (held_by_view == true) with 0 copy_into,
    //     leaving the spare conv snapshot bit-intact and matching serial decode bit-for-bit.
    {
        const qkv_v = try attn256RandBf16(rnd, &.{ 1, seq_v, c_dim }, s);
        defer _ = mlx.mlx_array_free(qkv_v);
        const z_v = try attn256RandBf16(rnd, &.{ 1, seq_v, value_dim }, s);
        defer _ = mlx.mlx_array_free(z_v);
        const ab_v = try attn256RandBf16(rnd, &.{ 1, seq_v, 2 * hv }, s);
        defer _ = mlx.mlx_array_free(ab_v);
        const proj_v = GdnProjected{ .qkv = qkv_v, .z = z_v, .a = ab_v, .b = ab_v, .ab_packed = true };

        xfm.spec_capture_ssm = true;
        const y_v = (try tryGdnDecodeRecur(&xfm, &la, &ssm_dir, dims_v, &proj_v, q_scale, k_scale, null)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(y_v);

        var snap_spare_conv = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(snap_spare_conv);
        try mlx.check(mlx.mlx_array_set(&snap_spare_conv, ssm_dir.conv_fixed[ssm_dir.conv_turn].?));
        const snap_spare_copy = try materializedOwnedCopy(s, snap_spare_conv);
        defer _ = mlx.mlx_array_free(snap_spare_copy);

        try mlx.check(mlx.mlx_synchronize(s));
        core.resetKernelProfile();
        try ssm_cache.ssmRollbackFromCapture(&ssm_dir, 2, @intCast(seq_v), s);
        try mlx.check(mlx.mlx_synchronize(s));
        try testing.expectEqual(@as(u64, 0), countCopyInto());
        ssm_cache.ssmFreeSpecCapture(&ssm_dir);

        try testing.expect(try test_support.qsaArraysAllEqual(snap_spare_copy, snap_spare_conv, s));

        xfm.spec_capture_ssm = false;
        for (0..3) |tok| {
            const t_c: c_int = @intCast(tok);
            var q1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q1);
            var z1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(z1);
            var ab1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ab1);
            try mlx.check(mlx.mlx_slice(&q1, qkv_v, &.{ 0, t_c, 0 }, 3, &.{ 1, t_c + 1, c_dim }, 3, &.{ 1, 1, 1 }, 3, s));
            try mlx.check(mlx.mlx_slice(&z1, z_v, &.{ 0, t_c, 0 }, 3, &.{ 1, t_c + 1, value_dim }, 3, &.{ 1, 1, 1 }, 3, s));
            try mlx.check(mlx.mlx_slice(&ab1, ab_v, &.{ 0, t_c, 0 }, 3, &.{ 1, t_c + 1, 2 * hv }, 3, &.{ 1, 1, 1 }, 3, s));
            const p1 = GdnProjected{ .qkv = q1, .z = z1, .a = ab1, .b = ab1, .ab_packed = true };
            const yr = (try tryGdnDecodeRecur(&xfm, &la, &ssm_ref, dims1, &p1, q_scale, k_scale, null)) orelse return error.TestUnexpectedResult;
            _ = mlx.mlx_array_free(yr);
        }
        try testing.expect(try test_support.qsaArraysAllEqual(ssm_ref.conv_state, ssm_dir.conv_state, s));
        try testing.expect(try test_support.qsaArraysAllEqual(ssm_ref.ssm_state, ssm_dir.ssm_state, s));
    }

    // (d) Fault sweep over `ssmRollbackFromCapture`: zero double-releases and clean direct retry recovery.
    {
        const qkv_v = try attn256RandBf16(rnd, &.{ 1, seq_v, c_dim }, s);
        defer _ = mlx.mlx_array_free(qkv_v);
        const z_v = try attn256RandBf16(rnd, &.{ 1, seq_v, value_dim }, s);
        defer _ = mlx.mlx_array_free(z_v);
        const ab_v = try attn256RandBf16(rnd, &.{ 1, seq_v, 2 * hv }, s);
        defer _ = mlx.mlx_array_free(ab_v);
        const proj_v = GdnProjected{ .qkv = qkv_v, .z = z_v, .a = ab_v, .b = ab_v, .ab_packed = true };

        xfm.spec_capture_ssm = true;
        const y_v = (try tryGdnDecodeRecur(&xfm, &la, &ssm_dir, dims_v, &proj_v, q_scale, k_scale, null)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(y_v);

        const dr0 = core.doubleReleases();
        var hit_err = false;
        var step_n: u32 = 1;
        while (step_n <= 24) : (step_n += 1) {
            mlx.fault.arm(step_n);
            defer mlx.fault.disarm();
            const res = ssm_cache.ssmRollbackFromCapture(&ssm_dir, 1, @intCast(seq_v), s);
            mlx.fault.disarm();
            if (res) |_| {
                break;
            } else |_| {
                hit_err = true;
            }
        }
        try testing.expect(hit_err);
        try testing.expectEqual(dr0, core.doubleReleases());
        // Retry without fault must succeed cleanly via direct rollback with 0 copy_into even if a prior fault nulled ssm_state.
        try mlx.check(mlx.mlx_synchronize(s));
        core.resetKernelProfile();
        try ssm_cache.ssmRollbackFromCapture(&ssm_dir, 1, @intCast(seq_v), s);
        try mlx.check(mlx.mlx_synchronize(s));
        try testing.expectEqual(@as(u64, 0), countCopyInto());
        ssm_cache.ssmFreeSpecCapture(&ssm_dir);

        xfm.spec_capture_ssm = false;
        for (0..2) |tok| {
            const t_c: c_int = @intCast(tok);
            var q1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(q1);
            var z1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(z1);
            var ab1 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ab1);
            try mlx.check(mlx.mlx_slice(&q1, qkv_v, &.{ 0, t_c, 0 }, 3, &.{ 1, t_c + 1, c_dim }, 3, &.{ 1, 1, 1 }, 3, s));
            try mlx.check(mlx.mlx_slice(&z1, z_v, &.{ 0, t_c, 0 }, 3, &.{ 1, t_c + 1, value_dim }, 3, &.{ 1, 1, 1 }, 3, s));
            try mlx.check(mlx.mlx_slice(&ab1, ab_v, &.{ 0, t_c, 0 }, 3, &.{ 1, t_c + 1, 2 * hv }, 3, &.{ 1, 1, 1 }, 3, s));
            const p1 = GdnProjected{ .qkv = q1, .z = z1, .a = ab1, .b = ab1, .ab_packed = true };
            const yr = (try tryGdnDecodeRecur(&xfm, &la, &ssm_ref, dims1, &p1, q_scale, k_scale, null)) orelse return error.TestUnexpectedResult;
            _ = mlx.mlx_array_free(yr);
        }
        try testing.expect(try test_support.qsaArraysAllEqual(ssm_ref.conv_state, ssm_dir.conv_state, s));
        try testing.expect(try test_support.qsaArraysAllEqual(ssm_ref.ssm_state, ssm_dir.ssm_state, s));
    }

    // Non-sole snapshot safety: holding an external view on spec_ab_fixed prevents direct_ab overwrite.
    {
        try fixed_ring.writeFixed(&ssm_dir.spec_ab_fixed, sent_ab, &.{ seq_v * 2 * hv, 1 }, s);
        var ext_view = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ext_view);
        try mlx.check(mlx.mlx_array_set(&ext_view, ssm_dir.spec_ab_fixed.?));

        const qkv_v = try attn256RandBf16(rnd, &.{ 1, seq_v, c_dim }, s);
        defer _ = mlx.mlx_array_free(qkv_v);
        const z_v = try attn256RandBf16(rnd, &.{ 1, seq_v, value_dim }, s);
        defer _ = mlx.mlx_array_free(z_v);
        const ab_v = try attn256RandBf16(rnd, &.{ 1, seq_v, 2 * hv }, s);
        defer _ = mlx.mlx_array_free(ab_v);
        const proj_v = GdnProjected{ .qkv = qkv_v, .z = z_v, .a = ab_v, .b = ab_v, .ab_packed = true };

        xfm.spec_capture_ssm = true;
        const y_v = (try tryGdnDecodeRecur(&xfm, &la, &ssm_dir, dims_v, &proj_v, q_scale, k_scale, null)) orelse return error.TestUnexpectedResult;
        defer _ = mlx.mlx_array_free(y_v);
        try testing.expect(try test_support.qsaArraysAllEqual(sent_ab, ext_view, s));
        ssm_cache.ssmFreeSpecCapture(&ssm_dir);
    }

    // Ownership safety: `holdSpecReplayDirect` borrows `view` without freeing it, so caller retains
    // its ref cleanly (no double-free in `defer f.deinit()`) and `sole` returns once both refs drop.
    {
        var view = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&view, ssm_dir.spec_ab_fixed.?));
        const qkv_v = try attn256RandBf16(rnd, &.{ 1, seq_v, c_dim }, s);
        defer _ = mlx.mlx_array_free(qkv_v);
        const geo = gdn_decode.Geometry{ .hk = hk, .hv = hv, .dk = dk, .dv = dv };
        const inputs = gdn_decode.Inputs{
            .qkv = qkv_v,
            .a = view,
            .b = view,
            .conv_state = ssm_dir.conv_state,
            .ssm_state = ssm_dir.ssm_state,
            .conv_w = la.conv1d_w,
            .A_log = la.A_log,
            .dt_bias = la.dt_bias,
            .q_scale = q_scale,
            .k_scale = k_scale,
            .gate_dtype = .bfloat16,
        };
        var saved_ssm = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&saved_ssm, ssm_dir.ssm_state));
        defer if (ssm_dir.ssm_state.ctx == null) {
            ssm_dir.ssm_state = saved_ssm;
        } else {
            _ = mlx.mlx_array_free(saved_ssm);
        };
        try holdSpecReplayDirect(&ssm_dir, geo, inputs, view);
        ssm_cache.ssmFreeSpecCapture(&ssm_dir);
        // Caller's `view` must still be live (not freed by `holdSpecReplayDirect`).
        try testing.expect(!(try mlx.engine.sole(ssm_dir.spec_ab_fixed.?)));
        try testing.expect(try test_support.qsaArraysAllEqual(ssm_dir.spec_ab_fixed.?, view, s));
        _ = mlx.mlx_array_free(view);
        try testing.expect(try mlx.engine.sole(ssm_dir.spec_ab_fixed.?));
    }
}

test "issue #1053: gatedDeltaNetProjected dtype cast inside active arena lands in ssm_fixed or refuses without escaping" {
    try mlx.requireGpu();
    const core = @import("../tensor/core.zig");
    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();

    const page: u64 = 16 << 20;
    try core.arenaFor(.{ .g = page, .h = 1 << 20 });
    defer core.arenaRelease() catch {};

    const hk: c_int = 16;
    const hv: c_int = 32;
    const dk: c_int = 128;
    const dv: c_int = 128;
    const kernel: c_int = 4;
    const key_dim = hk * dk;
    const value_dim = hv * dv;
    const c_dim = key_dim * 2 + value_dim;
    const seq_v: c_int = 3;
    const conv_elems: c_int = (kernel - 1) * c_dim;
    const ssm_elems: c_int = hv * dv * dk;

    var xfm = test_support.testTrunk("qwen4_exp");
    xfm.allocator = testing.allocator;
    xfm.s = s;
    xfm.config.linear_num_key_heads = @intCast(hk);
    xfm.config.linear_num_value_heads = @intCast(hv);
    xfm.config.linear_key_head_dim = @intCast(dk);
    xfm.config.linear_value_head_dim = @intCast(dv);
    xfm.config.linear_conv_kernel_dim = @intCast(kernel);
    xfm.config.rms_norm_eps = 1e-6;
    xfm.config.kda_sigmoid_out_gate = false;
    xfm.config.gdn_state_f32 = false;
    defer {
        if (qwen4_state.ofConst(&xfm).gdn_q_scale) |a| _ = mlx.mlx_array_free(a);
        if (qwen4_state.ofConst(&xfm).gdn_k_scale) |a| _ = mlx.mlx_array_free(a);
        if (qwen4_state.ofConst(&xfm).gdn_eps) |a| _ = mlx.mlx_array_free(a);
    }

    var prng = std.Random.DefaultPrng.init(0x1053);
    const rnd = prng.random();
    var la: LinearAttnWeights = undefined;
    var dummy_x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(dummy_x);
    var ssm_no_fixed: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
    var ssm_with_fixed: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
    defer {
        for ([_]*SSMCacheEntry{ &ssm_no_fixed, &ssm_with_fixed }) |e| {
            if (e.conv_state.ctx != null) _ = mlx.mlx_array_free(e.conv_state);
            if (e.ssm_state.ctx != null) _ = mlx.mlx_array_free(e.ssm_state);
            ssm_cache.ssmFreeSpecCapture(e);
            ssm_cache.ssmFreeFixed(e);
        }
    }

    {
        const w = core.widePhase();
        defer w.end();
        try prepareSharedConstants(&xfm);
        _ = try getGdnEps(&xfm);
        const a_log_bf = try attn256RandBf16(rnd, &.{hv}, s);
        defer _ = mlx.mlx_array_free(a_log_bf);
        la.A_log = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&la.A_log, a_log_bf, .float32, s));
        la.conv1d_w = try attn256RandBf16(rnd, &.{ c_dim, kernel, 1 }, s);
        la.dt_bias = try attn256RandBf16(rnd, &.{hv}, s);
        la.norm_w = try attn256RandBf16(rnd, &.{dv}, s);
        try mlx.check(mlx.mlx_zeros(&dummy_x, &[_]c_int{ 1, seq_v, value_dim }, 3, .bfloat16, s));

        // Both entries start with a restored float32 ssm_state while load wants bfloat16.
        ssm_no_fixed.conv_state = try attn256RandBf16(rnd, &.{ 1, kernel - 1, c_dim }, s);
        ssm_no_fixed.ssm_state = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_ones(&ssm_no_fixed.ssm_state, &[_]c_int{ 1, hv, dv, dk }, 4, .float32, s));

        try fixed_ring.ensureSlice(&ssm_with_fixed.conv_fixed, conv_elems, .bfloat16, s);
        try fixed_ring.ensureSlice(&ssm_with_fixed.ssm_fixed, ssm_elems, .bfloat16, s);
        try fixed_ring.ensureCap(&ssm_with_fixed.spec_conv_fixed, (kernel - 1 + seq_v) * c_dim, .bfloat16, s);
        try fixed_ring.ensureCap(&ssm_with_fixed.spec_ab_fixed, seq_v * 2 * hv, .bfloat16, s);
        try fixed_ring.ensureCap(&ssm_with_fixed.spec_a_fixed, seq_v * hv, .bfloat16, s);
        try fixed_ring.ensureCap(&ssm_with_fixed.spec_b_fixed, seq_v * hv, .bfloat16, s);
        try fixed_ring.ensureCap(&ssm_with_fixed.spec_state_fixed, (seq_v - 1) * ssm_elems, .bfloat16, s);
        const c0 = try attn256RandBf16(rnd, &.{ 1, kernel - 1, c_dim }, s);
        defer _ = mlx.mlx_array_free(c0);
        ssm_with_fixed.conv_state = try fixed_ring.storeFixedPair(&ssm_with_fixed.conv_fixed, &ssm_with_fixed.conv_turn, c0, conv_elems, s);
        ssm_with_fixed.ssm_state = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_ones(&ssm_with_fixed.ssm_state, &[_]c_int{ 1, hv, dv, dk }, 4, .float32, s));
        try mlx.check(mlx.mlx_array_eval(ssm_no_fixed.ssm_state));
        try mlx.check(mlx.mlx_array_eval(ssm_with_fixed.ssm_state));
        // Warm GDN decode kernel probe outside the arena (matching Cooler's pre-seal warmKernels).
        var ssm_warm: SSMCacheEntry = .{ .conv_state = .{ .ctx = null }, .ssm_state = .{ .ctx = null }, .initialized = true };
        defer {
            if (ssm_warm.conv_state.ctx != null) _ = mlx.mlx_array_free(ssm_warm.conv_state);
            if (ssm_warm.ssm_state.ctx != null) _ = mlx.mlx_array_free(ssm_warm.ssm_state);
            ssm_cache.ssmFreeSpecCapture(&ssm_warm);
        }
        ssm_warm.conv_state = try attn256RandBf16(rnd, &.{ 1, kernel - 1, c_dim }, s);
        ssm_warm.ssm_state = try attn256RandBf16(rnd, &.{ 1, hv, dv, dk }, s);
        const w_proj = GdnVerifyInputs{
            .qkv = try attn256RandBf16(rnd, &.{ 1, seq_v, c_dim }, s),
            .z = try attn256RandBf16(rnd, &.{ 1, seq_v, value_dim }, s),
            .a = try attn256RandBf16(rnd, &.{ 1, seq_v, hv }, s),
            .b = try attn256RandBf16(rnd, &.{ 1, seq_v, hv }, s),
        };
        xfm.spec_capture_ssm = true;
        const wy = try gatedDeltaNetProjected(&xfm, dummy_x, &la, &ssm_warm, 0, 1, seq_v, false, w_proj, true);
        _ = mlx.mlx_array_free(wy);
        try mlx.check(mlx.mlx_synchronize(s));
    }
    defer {
        _ = mlx.mlx_array_free(la.conv1d_w);
        _ = mlx.mlx_array_free(la.A_log);
        _ = mlx.mlx_array_free(la.dt_bias);
        _ = mlx.mlx_array_free(la.norm_w);
    }

    const no_fixed_ptr0 = mlx.engine.storePointer(ssm_no_fixed.ssm_state);

    // 1. Without ssm_fixed, dtype cast inside an active arena MUST refuse with FixedBlocksHeld
    //    without overwriting ssm.ssm_state or escaping any arena store.
    {
        try core.beginWide();
        errdefer core.abortWide();
        {
            const qkv = try attn256RandBf16(rnd, &.{ 1, seq_v, c_dim }, s);
            const z = try attn256RandBf16(rnd, &.{ 1, seq_v, value_dim }, s);
            const a_in = try attn256RandBf16(rnd, &.{ 1, seq_v, hv }, s);
            const b_in = try attn256RandBf16(rnd, &.{ 1, seq_v, hv }, s);
            xfm.spec_capture_ssm = true;
            const proj = GdnVerifyInputs{ .qkv = qkv, .z = z, .a = a_in, .b = b_in };
            try expectError(
                error.FixedBlocksHeld,
                gatedDeltaNetProjected(&xfm, dummy_x, &la, &ssm_no_fixed, 0, 1, seq_v, false, proj, true),
            );
            _ = core.takeRefusal();
        }
        try core.endWide();
    }
    try testing.expectEqual(no_fixed_ptr0, mlx.engine.storePointer(ssm_no_fixed.ssm_state));

    // 2. With ssm_fixed pre-allocated, dtype cast + spec_capture_ssm inside an active arena lands
    //    in ssm_fixed (persistent), leaving 0 escaped stores on endWide() and bindable state after.
    {
        try core.beginWide();
        errdefer core.abortWide();
        {
            const qkv = try attn256RandBf16(rnd, &.{ 1, seq_v, c_dim }, s);
            const z = try attn256RandBf16(rnd, &.{ 1, seq_v, value_dim }, s);
            const a_in = try attn256RandBf16(rnd, &.{ 1, seq_v, hv }, s);
            const b_in = try attn256RandBf16(rnd, &.{ 1, seq_v, hv }, s);
            xfm.spec_capture_ssm = true;
            const proj = GdnVerifyInputs{ .qkv = qkv, .z = z, .a = a_in, .b = b_in };
            const y = try gatedDeltaNetProjected(&xfm, dummy_x, &la, &ssm_with_fixed, 0, 1, seq_v, false, proj, true);
            defer _ = mlx.mlx_array_free(y);
        }
        try core.endWide();
    }
    try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(ssm_with_fixed.ssm_state));
    // Verify both live ssm_state AND spec_replay rollback are persistent and bindable after endWide().
    try ssm_cache.ssmRollbackFromCapture(&ssm_with_fixed, 0, @intCast(seq_v), s);
    var probe = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(probe);
    try mlx.check(mlx.mlx_add(&probe, ssm_with_fixed.ssm_state, ssm_with_fixed.ssm_state, s));
    try mlx.check(mlx.mlx_array_eval(probe));
}

test "stock capture trims to T-1 rows and conv1dWithCache overwrites tail directly at L >= h (SsmRollback.stock_trim, Conv1dWindow.overwrite)" {
    // Anchored to `proof/ssm-gdn/SsmRollback.lean` (`stock_trim`, `trimmed_saving`)
    // and `proof/ssm-gdn/Conv1dWindow.lean` (`overwrite`).
    try mlx.requireGpu();
    const s = mlx.gpuStream();

    // 1. `specStateSlotsFor` returns `max_rows - 1` when `gdn_verify_fold_override` forces capture.
    var cfg: @import("../model.zig").ModelConfig = .{};
    cfg.linear_conv_kernel_dim = 4;
    cfg.linear_key_head_dim = 128;
    cfg.linear_value_head_dim = 128;
    cfg.linear_num_key_heads = 4;
    cfg.linear_num_value_heads = 32;
    const saved_override = gdn_verify_fold_override;
    gdn_verify_fold_override = true;
    defer gdn_verify_fold_override = saved_override;
    const max_r: u64 = @intCast(maxSpecVerifyRowsFor(&cfg));
    try testing.expectEqual(max_r - 1, specStateSlotsFor(&cfg));

    // 2. `runGdnRecurrence` with `spec_capture_ssm = true` at T=4 emits `[3, B, Hv, Dv, Dk]`,
    //    matching serial decode at accepted=0..2 and rejecting full-accept rollback (accepted=3).
    const B: c_int = 1;
    const T: c_int = 4;
    const Hk: c_int = 2;
    const Hv: c_int = 4;
    const Dk: c_int = 32;
    const Dv: c_int = 32;
    var prng = std.Random.DefaultPrng.init(0x570C_7A11);
    const rnd = prng.random();
    const q = try attn256RandBf16(rnd, &.{ B, T, Hk, Dk }, s);
    defer _ = mlx.mlx_array_free(q);
    const k = try attn256RandBf16(rnd, &.{ B, T, Hk, Dk }, s);
    defer _ = mlx.mlx_array_free(k);
    const v = try attn256RandBf16(rnd, &.{ B, T, Hv, Dv }, s);
    defer _ = mlx.mlx_array_free(v);
    var g = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(g);
    try mlx.check(mlx.mlx_ones(&g, &[_]c_int{ B, T, Hv }, 3, .bfloat16, s));
    var beta = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(beta);
    try mlx.check(mlx.mlx_ones(&beta, &[_]c_int{ B, T, Hv }, 3, .bfloat16, s));

    var cache = try KVCache.init(testing.allocator, 0);
    defer cache.deinit();
    var xfm = std.mem.zeroInit(Trunk, .{ .s = s, .allocator = testing.allocator, .cache = cache });
    xfm.spec_capture_ssm = true;
    var ssm: SSMCacheEntry = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = true };
    defer {
        ssm_cache.ssmFreeSpecCapture(&ssm);
        _ = mlx.mlx_array_free(ssm.conv_state);
        _ = mlx.mlx_array_free(ssm.ssm_state);
    }
    const dims = GdnStageDims{
        .batch = B,
        .seq_len = T,
        .num_k_heads = Hk,
        .num_v_heads = Hv,
        .dk = Dk,
        .dv = Dv,
        .key_dim = Hk * Dk,
        .value_dim = Hv * Dv,
        .conv_dim = 2 * Hk * Dk + Hv * Dv,
        .kernel = 4,
        .is_prefill = false,
        .skip_output = false,
    };
    const pre = GdnStagePrework{ .q_scaled = q, .k_scaled = k, .v_heads = v, .g = g, .beta = beta };
    const y = try runGdnRecurrence(&xfm, &ssm, dims, &pre, .bfloat16);
    defer _ = mlx.mlx_array_free(y);
    try testing.expect(ssm.spec_state_seq.ctx != null);
    const seq_sh = mlx.getShape(ssm.spec_state_seq);
    try testing.expectEqual(@as(usize, 5), seq_sh.len);
    try testing.expectEqual(T - 1, seq_sh[0]);
    try expectError(error.SsmRollbackOutOfBounds, ssm_cache.ssmRollbackFromCapture(&ssm, 3, @intCast(T), s));

    // 3. `Conv1dWindow.overwrite`: at L >= h (L=3, 5; kernel=4 -> h=3), `conv1dWithCache`
    //    produces the exact last 3 rows of `x`, independent of prior history `s`.
    xfm.spec_capture_ssm = false;
    const cdim: c_int = 8;
    const kernel: c_int = 4;
    var conv_w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(conv_w);
    try mlx.check(mlx.mlx_ones(&conv_w, &[_]c_int{ cdim, kernel, 1 }, 3, .bfloat16, s));
    for ([_]c_int{ 3, 5 }) |L| {
        const x = try attn256RandBf16(rnd, &.{ 1, L, cdim }, s);
        defer _ = mlx.mlx_array_free(x);
        var e_cold: SSMCacheEntry = .{ .conv_state = mlx.mlx_array_new(), .ssm_state = mlx.mlx_array_new(), .initialized = false };
        var e_warm: SSMCacheEntry = .{ .conv_state = try attn256RandBf16(rnd, &.{ 1, kernel - 1, cdim }, s), .ssm_state = mlx.mlx_array_new(), .initialized = true };
        defer {
            _ = mlx.mlx_array_free(e_cold.conv_state);
            _ = mlx.mlx_array_free(e_warm.conv_state);
        }
        const out_cold = try conv1dWithCache(&xfm, x, conv_w, null, &e_cold, 1, cdim, kernel, false);
        defer _ = mlx.mlx_array_free(out_cold);
        const out_warm = try conv1dWithCache(&xfm, x, conv_w, null, &e_warm, 1, cdim, kernel, false);
        defer _ = mlx.mlx_array_free(out_warm);

        var want_tail = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(want_tail);
        try mlx.check(mlx.mlx_slice(&want_tail, x, &[_]c_int{ 0, L - (kernel - 1), 0 }, 3, &[_]c_int{ 1, L, cdim }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
        const eq_cold = try gdnBitEqualFlag(s, e_cold.conv_state, want_tail);
        defer _ = mlx.mlx_array_free(eq_cold);
        const eq_warm = try gdnBitEqualFlag(s, e_warm.conv_state, want_tail);
        defer _ = mlx.mlx_array_free(eq_warm);
        try gdnEvalFlags(&.{ eq_cold, eq_warm });
    }
}

test "gdn recur FC: TL > 9 resolves via sushi.metallib and matches serial decode bit-for-bit" {
    const Geometry = gdn_decode.Geometry;
    const Inputs = gdn_decode.Inputs;
    const Replay = gdn_decode.Replay;
    const K1S_SOURCE = gdn_decode.K1S_SOURCE;
    const K1S_FOLD_SOURCE = gdn_decode.K1S_FOLD_SOURCE;
    const K1S_NOCAP_SOURCE = gdn_decode.K1S_NOCAP_SOURCE;
    const SPLIT = gdn_decode.SPLIT;
    const NT = gdn_decode.NT;
    const FOLD_NT = gdn_decode.FOLD_NT;
    const buildConfig = gdn_decode.buildConfig;
    const buildFoldConfig = gdn_decode.buildFoldConfig;
    const expectPairsAllEqual = gdn_decode.expectPairsAllEqual;
    const foldCapFor = gdn_decode.foldCapFor;
    const makeKernel = gdn_decode.makeKernel;
    const rowsOf = gdn_decode.rowsOf;
    const step = gdn_decode.step;
    const stepFold = gdn_decode.stepFold;
    const stepFoldDecode = gdn_decode.stepFoldDecode;
    const stepFoldNocap = gdn_decode.stepFoldNocap;
    const replayState = gdn_decode.replayState;
    const qsaArraysAllEqual = test_support.qsaArraysAllEqual;
    const HEADER = GDN_KERNEL_HEADER;
    _ = .{ &Geometry, &Inputs, &Replay, &K1S_SOURCE, &K1S_FOLD_SOURCE, &K1S_NOCAP_SOURCE, &SPLIT, &NT, &FOLD_NT, &buildConfig, &buildFoldConfig, &expectPairsAllEqual, &foldCapFor, &makeKernel, &rowsOf, &step, &stepFold, &stepFoldDecode, &stepFoldNocap, &replayState, &qsaArraysAllEqual, &HEADER };
    try mlx.requireGpu();
    try testing.expectEqual(@as(c_int, 2), foldCapFor(0));
    try testing.expectEqual(@as(c_int, 2), foldCapFor(1));
    try testing.expectEqual(@as(c_int, 2), foldCapFor(2));
    try testing.expectEqual(@as(c_int, 4), foldCapFor(3));
    try testing.expectEqual(@as(c_int, 4), foldCapFor(4));
    try testing.expectEqual(@as(c_int, 9), foldCapFor(5));
    try testing.expectEqual(@as(c_int, 9), foldCapFor(9));
    try testing.expectEqual(@as(c_int, 9), foldCapFor(10));
    try testing.expectEqual(@as(c_int, 9), foldCapFor(19));

    const s = mlx.engine.stream();
    const scope = mlx.engine.enter(s);
    defer scope.end();
    const g: Geometry = .{ .hk = 1, .hv = 2, .dk = 128, .dv = 128 };
    const c: c_int = 2 * g.hk * g.dk + g.hv * g.dv;

    const randArr = struct {
        fn make(r: std.Random, shape: []const c_int, dtype: mlx.mlx_dtype, st: mlx.mlx_stream) !mlx.mlx_array {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            const buf = try testing.allocator.alloc(f32, n);
            defer testing.allocator.free(buf);
            for (buf) |*v| v.* = (r.float(f32) - 0.5) * 0.5;
            const a32 = try mlx.newData(buf.ptr, shape, .float32);
            defer _ = mlx.mlx_array_free(a32);
            if (dtype == .float32) {
                var copy = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(copy);
                try mlx.check(mlx.mlx_astype(&copy, a32, .float32, st));
                return copy;
            }
            var out = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_astype(&out, a32, dtype, st));
            return out;
        }
    }.make;

    // Cover 2-chunk (TL = 10 = 9+1, TL = 18 = 9+9 exact multiple) and 3-chunk (TL = 19 = 9+9+1),
    // plus both GATE_F32=1/StT=f32 and GATE_F32=0/StT=bf16.
    const Case = struct { tl: c_int, state: mlx.mlx_dtype, gate: mlx.mlx_dtype, seed: u64 };
    const cases = [_]Case{
        .{ .tl = 19, .state = .float32, .gate = .float32, .seed = 0x71_19 },
        .{ .tl = 19, .state = .bfloat16, .gate = .bfloat16, .seed = 0x71_1A },
        .{ .tl = 18, .state = .float32, .gate = .bfloat16, .seed = 0x71_18 },
        .{ .tl = 10, .state = .bfloat16, .gate = .float32, .seed = 0x71_10 },
    };

    const k_cap = try makeKernel("sushi_gdn_decode_recur_seq", &.{ "y", "conv_out", "state_out", "state_seq" }, K1S_SOURCE);
    defer _ = mlx.mlx_fast_metal_kernel_free(k_cap);
    const k_nocap = try makeKernel("sushi_gdn_decode_recur_seq_nocap", &.{ "y", "conv_out", "state_out" }, K1S_NOCAP_SOURCE);
    defer _ = mlx.mlx_fast_metal_kernel_free(k_nocap);
    const f_ins_n = [_][*:0]const u8{ "qkv", "a_in", "b_in", "conv_state", "state_in", "conv_w", "A_log", "dt_bias", "q_scale", "k_scale", "z", "norm_w", "eps" };
    const f_outs_n = [_][*:0]const u8{ "gated", "conv_out", "state_out", "state_seq", "conv_in" };
    const fiv = mlx.mlx_vector_string_new_data(&f_ins_n, f_ins_n.len);
    defer _ = mlx.mlx_vector_string_free(fiv);
    const fov = mlx.mlx_vector_string_new_data(&f_outs_n, f_outs_n.len);
    defer _ = mlx.mlx_vector_string_free(fov);
    const fk = mlx.mlx_fast_metal_kernel_new("sushi_gdn_verify_fold", fiv, fov, K1S_FOLD_SOURCE, HEADER, true, false);
    if (fk.ctx == null) return error.MetalKernelCompileFailed;
    defer _ = mlx.mlx_fast_metal_kernel_free(fk);

    var fold_noted = false;
    for (cases) |tc| {
        const tl = tc.tl;
        const tlu: usize = @intCast(tl);
        var prng = std.Random.DefaultPrng.init(tc.seed);
        const rnd = prng.random();

        const qkv = try randArr(rnd, &.{ 1, tl, c }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(qkv);
        const a_in = try randArr(rnd, &.{ 1, tl, g.hv }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(a_in);
        const b_in = try randArr(rnd, &.{ 1, tl, g.hv }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(b_in);
        const conv_state = try randArr(rnd, &.{ 1, 3, c }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(conv_state);
        const state_in = try randArr(rnd, &.{ 1, g.hv, g.dv, g.dk }, tc.state, s);
        defer _ = mlx.mlx_array_free(state_in);
        const conv_w = try randArr(rnd, &.{ c, 4, 1 }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(conv_w);
        const A_log = try randArr(rnd, &.{g.hv}, .float32, s);
        defer _ = mlx.mlx_array_free(A_log);
        const dt_bias = try randArr(rnd, &.{g.hv}, .bfloat16, s);
        defer _ = mlx.mlx_array_free(dt_bias);
        const q_scale = try randArr(rnd, &.{}, .bfloat16, s);
        defer _ = mlx.mlx_array_free(q_scale);
        const k_scale = try randArr(rnd, &.{}, .bfloat16, s);
        defer _ = mlx.mlx_array_free(k_scale);
        const z = try randArr(rnd, &.{ 1, tl, g.hv * g.dv }, .bfloat16, s);
        defer _ = mlx.mlx_array_free(z);
        const norm_w = try randArr(rnd, &.{g.dv}, .bfloat16, s);
        defer _ = mlx.mlx_array_free(norm_w);
        const eps = try mlx.newFloat(1e-6);
        defer _ = mlx.mlx_array_free(eps);

        // Reference: tl serial single-token steps via step(t_len = 1).
        var cur_conv = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&cur_conv, conv_state));
        defer _ = mlx.mlx_array_free(cur_conv);
        var cur_state = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_array_set(&cur_state, state_in));
        defer _ = mlx.mlx_array_free(cur_state);
        var ys: [19]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (ys) |arr| if (arr.ctx != null) {
            _ = mlx.mlx_array_free(arr);
        };
        var seq_states: [18]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (seq_states) |arr| if (arr.ctx != null) {
            _ = mlx.mlx_array_free(arr);
        };
        for (0..tlu) |ti| {
            const t_i: c_int = @intCast(ti);
            const q1 = try rowsOf(qkv, t_i, t_i + 1, s);
            defer _ = mlx.mlx_array_free(q1);
            const a1 = try rowsOf(a_in, t_i, t_i + 1, s);
            defer _ = mlx.mlx_array_free(a1);
            const b1 = try rowsOf(b_in, t_i, t_i + 1, s);
            defer _ = mlx.mlx_array_free(b1);
            var r = (try step(g, 1, .{
                .qkv = q1,
                .a = a1,
                .b = b1,
                .conv_state = cur_conv,
                .ssm_state = cur_state,
                .conv_w = conv_w,
                .A_log = A_log,
                .dt_bias = dt_bias,
                .q_scale = q_scale,
                .k_scale = k_scale,
                .gate_dtype = tc.gate,
            }, false, s)) orelse return error.GdnStepDeclined;
            defer r.deinit();
            ys[ti] = r.y;
            r.y = .{ .ctx = null };
            _ = mlx.mlx_array_free(cur_conv);
            cur_conv = r.conv_state;
            r.conv_state = .{ .ctx = null };
            _ = mlx.mlx_array_free(cur_state);
            cur_state = r.ssm_state;
            r.ssm_state = .{ .ctx = null };
            if (ti + 1 < tlu) {
                seq_states[ti] = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_array_set(&seq_states[ti], cur_state));
            }
        }
        const y_vec = mlx.mlx_vector_array_new_data(&ys, tlu);
        defer _ = mlx.mlx_vector_array_free(y_vec);
        var ref_y = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_y);
        try mlx.check(mlx.mlx_concatenate_axis(&ref_y, y_vec, 1, s));

        const ins10 = [_]mlx.mlx_array{ qkv, a_in, b_in, conv_state, state_in, conv_w, A_log, dt_bias, q_scale, k_scale };
        const v10 = mlx.mlx_vector_array_new_data(&ins10, ins10.len);
        defer _ = mlx.mlx_vector_array_free(v10);
        for ([_]bool{ true, false }) |cap| {
            const cfg = try buildConfig(g, tl, tc.state, tc.gate, cap, 1);
            defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
            var ov = mlx.mlx_vector_array_new();
            defer _ = mlx.mlx_vector_array_free(ov);
            try mlx.check(mlx.mlx_fast_metal_kernel_apply(&ov, if (cap) k_cap else k_nocap, v10, cfg, s));
            var got_y = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(got_y);
            var got_conv = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(got_conv);
            var got_st = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(got_st);
            try mlx.check(mlx.mlx_vector_array_get(&got_y, ov, 0));
            try mlx.check(mlx.mlx_vector_array_get(&got_conv, ov, 1));
            try mlx.check(mlx.mlx_vector_array_get(&got_st, ov, 2));
            try testing.expect(try qsaArraysAllEqual(got_y, ref_y, s));
            try testing.expect(try qsaArraysAllEqual(got_conv, cur_conv, s));
            try testing.expect(try qsaArraysAllEqual(got_st, cur_state, s));
            if (cap) {
                var got_seq = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(got_seq);
                try mlx.check(mlx.mlx_vector_array_get(&got_seq, ov, 3));
                // Check every chunk boundary and final captured step: 0, 8, 9, tl-2.
                for ([_]usize{ 0, 8, 9, tlu - 2 }) |chk| {
                    if (chk + 1 >= tlu) continue;
                    const ci: c_int = @intCast(chk);
                    var sl = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(sl);
                    try mlx.check(mlx.mlx_slice(&sl, got_seq, &[_]c_int{ ci, 0, 0, 0, 0 }, 5, &[_]c_int{ ci + 1, 1, g.hv, g.dv, g.dk }, 5, &[_]c_int{ 1, 1, 1, 1, 1 }, 5, s));
                    var rsh = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(rsh);
                    try mlx.check(mlx.mlx_reshape(&rsh, sl, &[_]c_int{ 1, g.hv, g.dv, g.dk }, 4, s));
                    try testing.expect(try qsaArraysAllEqual(rsh, seq_states[chk], s));
                }
            }
        }

        // Verify fold at TL (CAP = 9 -> 2 or 3 chunks).
        const fcfg = try buildFoldConfig(.{ .g = g, .swish = true, .nt = FOLD_NT, .state = tc.state, .gate = tc.gate, .a_log = .float32 }, tl);
        defer _ = mlx.mlx_fast_metal_kernel_config_free(fcfg);
        const ins13 = [_]mlx.mlx_array{ qkv, a_in, b_in, conv_state, state_in, conv_w, A_log, dt_bias, q_scale, k_scale, z, norm_w, eps };
        const v13 = mlx.mlx_vector_array_new_data(&ins13, ins13.len);
        defer _ = mlx.mlx_vector_array_free(v13);
        var f_out = mlx.mlx_vector_array_new();
        defer _ = mlx.mlx_vector_array_free(f_out);
        // A GPU that grants the fold fewer than FOLD_NT threads a group is not served it (`stepFold` declines the
        // launch there, as an M1 Max's 832 does): the two recurrence kernels are held above, the fold's part said.
        mlx.setExpectedRefusal("Thread group size");
        const fold_rc = mlx.mlx_fast_metal_kernel_apply(&f_out, fk, v13, fcfg, s);
        mlx.setExpectedRefusal(null);
        if (fold_rc != 0) {
            if (!mlx.takeErrorIf("Thread group size")) return error.TensorError;
            if (!fold_noted) @import("../test_note.zig").notePartSkipped("the verify fold: this GPU grants it fewer than 1,024 threads a group");
            fold_noted = true;
            continue;
        }
        var f_gated = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f_gated);
        var f_conv = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f_conv);
        var f_st = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f_st);
        var f_seq = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f_seq);
        var f_cin = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(f_cin);
        try mlx.check(mlx.mlx_vector_array_get(&f_gated, f_out, 0));
        try mlx.check(mlx.mlx_vector_array_get(&f_conv, f_out, 1));
        try mlx.check(mlx.mlx_vector_array_get(&f_st, f_out, 2));
        try mlx.check(mlx.mlx_vector_array_get(&f_seq, f_out, 3));
        try mlx.check(mlx.mlx_vector_array_get(&f_cin, f_out, 4));
        try testing.expect(try qsaArraysAllEqual(f_conv, cur_conv, s));
        try testing.expect(try qsaArraysAllEqual(f_st, cur_state, s));
        for ([_]usize{ 0, 8, 9, tlu - 2 }) |chk| {
            if (chk + 1 >= tlu) continue;
            const ci: c_int = @intCast(chk);
            var f_sl = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(f_sl);
            try mlx.check(mlx.mlx_slice(&f_sl, f_seq, &[_]c_int{ ci, 0, 0, 0, 0 }, 5, &[_]c_int{ ci + 1, 1, g.hv, g.dv, g.dk }, 5, &[_]c_int{ 1, 1, 1, 1, 1 }, 5, s));
            var f_rsh = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(f_rsh);
            try mlx.check(mlx.mlx_reshape(&f_rsh, f_sl, &[_]c_int{ 1, g.hv, g.dv, g.dk }, 4, s));
            try testing.expect(try qsaArraysAllEqual(f_rsh, seq_states[chk], s));
        }
        const cin_parts = [_]mlx.mlx_array{ conv_state, qkv };
        const cin_vec = mlx.mlx_vector_array_new_data(&cin_parts, cin_parts.len);
        defer _ = mlx.mlx_vector_array_free(cin_vec);
        var ref_cin = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_cin);
        try mlx.check(mlx.mlx_concatenate_axis(&ref_cin, cin_vec, 1, s));
        try testing.expect(try qsaArraysAllEqual(f_cin, ref_cin, s));

        // Verify gated across all chunk boundaries via gdnNormGateFused on ref_y (serial reference),
        // chunked in <= 9-row slices so every tl (including 10, 18, 19) hits the decode normgate arm.
        const qgdn = @This();
        var g_parts: [3]mlx.mlx_array = @splat(.{ .ctx = null });
        defer for (g_parts) |arr| if (arr.ctx != null) {
            _ = mlx.mlx_array_free(arr);
        };
        var n_parts: usize = 0;
        var r0: c_int = 0;
        while (r0 < tl) : (r0 += 9) {
            const r1 = @min(tl, r0 + 9);
            var ry = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ry);
            try mlx.check(mlx.mlx_slice(&ry, ref_y, &[_]c_int{ 0, r0, 0, 0 }, 4, &[_]c_int{ 1, r1, g.hv, g.dv }, 4, &[_]c_int{ 1, 1, 1, 1 }, 4, s));
            const rz = try rowsOf(z, r0, r1, s);
            defer _ = mlx.mlx_array_free(rz);
            g_parts[n_parts] = (try qgdn.gdnNormGateFused(s, ry, rz, 0, g.hv * g.dv, norm_w, eps, true, g.hv, g.dv, 1, r1 - r0)) orelse return error.FusedDeclined;
            n_parts += 1;
        }
        const gp_vec = mlx.mlx_vector_array_new_data(&g_parts, n_parts);
        defer _ = mlx.mlx_vector_array_free(gp_vec);
        var ref_gated = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ref_gated);
        try mlx.check(mlx.mlx_concatenate_axis(&ref_gated, gp_vec, 1, s));
        try testing.expect(try qsaArraysAllEqual(f_gated, ref_gated, s));
    }

    // Verify maxTotalThreadsPerThreadgroup on the specialized FC pipelines (CAP in {2, 4, 9}, NSG in {1, 8}, HC).
    const catalog = @import("../metallib_resolve_abi.zig");
    const stock = @import("../tensor/stock.zig");
    const metal_mod = @import("../metal.zig");
    const vf_in = [_]catalog.RuntimeInput{
        .{ .name = "qkv", .dtype = .bfloat16 },
        .{ .name = "a_in", .dtype = .bfloat16 },
        .{ .name = "b_in", .dtype = .bfloat16 },
        .{ .name = "conv_state", .dtype = .bfloat16 },
        .{ .name = "state_in", .dtype = .float32 },
        .{ .name = "conv_w", .dtype = .bfloat16 },
        .{ .name = "A_log", .dtype = .float32 },
        .{ .name = "dt_bias", .dtype = .bfloat16 },
        .{ .name = "q_scale", .dtype = .bfloat16, .scalar = true },
        .{ .name = "k_scale", .dtype = .bfloat16, .scalar = true },
        .{ .name = "z", .dtype = .bfloat16 },
        .{ .name = "norm_w", .dtype = .bfloat16 },
        .{ .name = "eps", .dtype = .float32, .scalar = true },
    };
    const vf_out = [_]catalog.Dtype{ .bfloat16, .bfloat16, .float32, .float32, .bfloat16 };
    for ([_]i32{ 2, 4, 9 }) |cap_v| {
        var res: catalog.Resolved = .{};
        try testing.expect(catalog.resolve("sushi_gdn_verify_fold", &vf_in, &vf_out, &.{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "StT", .value = .{ .dtype = .float32 } },
            .{ .name = "GATE_F32", .value = .{ .int = 1 } },
            .{ .name = "HK", .value = .{ .int = 1 } },
            .{ .name = "HV", .value = .{ .int = 2 } },
            .{ .name = "DK", .value = .{ .int = 128 } },
            .{ .name = "DV", .value = .{ .int = 128 } },
            .{ .name = "C", .value = .{ .int = 512 } },
            .{ .name = "NT", .value = .{ .int = FOLD_NT } },
            .{ .name = "SPLIT", .value = .{ .int = 1 } },
            .{ .name = "CAP", .value = .{ .int = cap_v } },
            .{ .name = "TL", .value = .{ .int = cap_v } },
            .{ .name = "SWISH", .value = .{ .int = 1 } },
        }, &res));
        var ints_fc: [catalog.max_fc_ints]metal_mod.IntConstant = undefined;
        for (res.intSlice(), 0..) |ci, i| ints_fc[i] = .{ .index = ci.index, .value = ci.value };
        const p = try stock.kernelConstants(res.fnName(), res.hashKey(), &.{}, ints_fc[0..res.n_ints]);
        try testing.expect(p.max_threads >= 640);
    }
    const qp_in = [_]catalog.RuntimeInput{
        .{ .name = "q", .dtype = .bfloat16 },
        .{ .name = "k", .dtype = .uint32 },
        .{ .name = "v", .dtype = .uint32 },
        .{ .name = "scl", .dtype = .float32 },
        .{ .name = "blocks", .dtype = .int32 },
        .{ .name = "ksc", .dtype = .bfloat16 },
        .{ .name = "kbi", .dtype = .bfloat16 },
        .{ .name = "vsc", .dtype = .bfloat16 },
        .{ .name = "vbi", .dtype = .bfloat16 },
    };
    const qp_out = [_]catalog.Dtype{.bfloat16};
    for ([_]i32{ 1, 2, 8 }) |nsg_v| {
        var res: catalog.Resolved = .{};
        try testing.expect(catalog.resolve("sushi_attn_qsa256_packed", &qp_in, &qp_out, &.{
            .{ .name = "T", .value = .{ .dtype = .bfloat16 } },
            .{ .name = "NSG", .value = .{ .int = nsg_v } },
            .{ .name = "BK", .value = .{ .int = 32 } },
            .{ .name = "RATIO", .value = .{ .int = 4 } },
            .{ .name = "BITS", .value = .{ .int = 3 } },
            .{ .name = "GS", .value = .{ .int = 64 } },
        }, &res));
        var ints_fc: [catalog.max_fc_ints]metal_mod.IntConstant = undefined;
        for (res.intSlice(), 0..) |ci, i| ints_fc[i] = .{ .index = ci.index, .value = ci.value };
        const p = try stock.kernelConstants(res.fnName(), res.hashKey(), &.{}, ints_fc[0..res.n_ints]);
        try testing.expect(p.max_threads >= @as(usize, @intCast(nsg_v)) * 32);
    }

    // Relocated trunk GDN step kernels: valid Dk + KDA (InT=f32, BT=bf16) + OOB rejection + PSO occupancy.
    const gdn_ins = [_]catalog.RuntimeInput{
        .{ .name = "q", .dtype = .float32 },
        .{ .name = "k", .dtype = .float32 },
        .{ .name = "v", .dtype = .float32 },
        .{ .name = "g", .dtype = .float32 },
        .{ .name = "beta", .dtype = .bfloat16 },
        .{ .name = "state_in", .dtype = .float32 },
        .{ .name = "T", .dtype = .int32, .scalar = true },
    };
    const gdn_ok = [_]catalog.RuntimeTarg{
        .{ .name = "InT", .value = .{ .dtype = .float32 } },
        .{ .name = "StT", .value = .{ .dtype = .float32 } },
        .{ .name = "OutT", .value = .{ .dtype = .float32 } },
        .{ .name = "Dk", .value = .{ .int = 128 } },
        .{ .name = "Dv", .value = .{ .int = 128 } },
        .{ .name = "Hk", .value = .{ .int = 16 } },
        .{ .name = "Hv", .value = .{ .int = 48 } },
    };
    {
        var res: catalog.Resolved = .{};
        try testing.expect(catalog.resolve("gated_delta_step_vec", &gdn_ins, &.{ .float32, .float32 }, &gdn_ok, &res));
        var ints_fc: [catalog.max_fc_ints]metal_mod.IntConstant = undefined;
        for (res.intSlice(), 0..) |ci, i| ints_fc[i] = .{ .index = ci.index, .value = ci.value };
        const p = try stock.kernelConstants(res.fnName(), res.hashKey(), &.{}, ints_fc[0..res.n_ints]);
        try testing.expect(p.max_threads >= 640);
    }
    const gdn_seq_ins = gdn_ins ++ [_]catalog.RuntimeInput{
        .{ .name = "seq_stride", .dtype = .int32, .scalar = true },
    };
    var gdn_seq_ok = gdn_ok;
    gdn_seq_ok[2] = .{ .name = "OutT", .value = .{ .dtype = .bfloat16 } };
    {
        var res: catalog.Resolved = .{};
        try testing.expect(catalog.resolve("gated_delta_step_seq_vec", &gdn_seq_ins, &.{ .bfloat16, .float32, .float32 }, &gdn_seq_ok, &res));
        var ints_fc: [catalog.max_fc_ints]metal_mod.IntConstant = undefined;
        for (res.intSlice(), 0..) |ci, i| ints_fc[i] = .{ .index = ci.index, .value = ci.value };
        const p = try stock.kernelConstants(res.fnName(), res.hashKey(), &.{}, ints_fc[0..res.n_ints]);
        try testing.expect(p.max_threads >= 640);
    }
    for ([_][3]i32{ .{ 288, 16, 48 }, .{ 48, 16, 48 }, .{ 128, 16, 50 } }) |bad| {
        var res: catalog.Resolved = .{};
        const targs = [_]catalog.RuntimeTarg{
            .{ .name = "InT", .value = .{ .dtype = .float32 } },
            .{ .name = "StT", .value = .{ .dtype = .float32 } },
            .{ .name = "OutT", .value = .{ .dtype = .float32 } },
            .{ .name = "Dk", .value = .{ .int = bad[0] } },
            .{ .name = "Dv", .value = .{ .int = 128 } },
            .{ .name = "Hk", .value = .{ .int = bad[1] } },
            .{ .name = "Hv", .value = .{ .int = bad[2] } },
        };
        try testing.expect(!catalog.resolve("gated_delta_step_vec", &gdn_ins, &.{ .float32, .float32 }, &targs, &res));
    }
}

test "gdn decode fold and verify nocap fold match unfolded recur + normgate + conv_in bit-for-bit" {
    const Geometry = gdn_decode.Geometry;
    const Inputs = gdn_decode.Inputs;
    const Replay = gdn_decode.Replay;
    const K1S_SOURCE = gdn_decode.K1S_SOURCE;
    const K1S_FOLD_SOURCE = gdn_decode.K1S_FOLD_SOURCE;
    const K1S_NOCAP_SOURCE = gdn_decode.K1S_NOCAP_SOURCE;
    const SPLIT = gdn_decode.SPLIT;
    const NT = gdn_decode.NT;
    const FOLD_NT = gdn_decode.FOLD_NT;
    const buildConfig = gdn_decode.buildConfig;
    const buildFoldConfig = gdn_decode.buildFoldConfig;
    const expectPairsAllEqual = gdn_decode.expectPairsAllEqual;
    const foldCapFor = gdn_decode.foldCapFor;
    const makeKernel = gdn_decode.makeKernel;
    const rowsOf = gdn_decode.rowsOf;
    const step = gdn_decode.step;
    const stepFold = gdn_decode.stepFold;
    const stepFoldDecode = gdn_decode.stepFoldDecode;
    const stepFoldNocap = gdn_decode.stepFoldNocap;
    const replayState = gdn_decode.replayState;
    const qsaArraysAllEqual = test_support.qsaArraysAllEqual;
    const HEADER = GDN_KERNEL_HEADER;
    _ = .{ &Geometry, &Inputs, &Replay, &K1S_SOURCE, &K1S_FOLD_SOURCE, &K1S_NOCAP_SOURCE, &SPLIT, &NT, &FOLD_NT, &buildConfig, &buildFoldConfig, &expectPairsAllEqual, &foldCapFor, &makeKernel, &rowsOf, &step, &stepFold, &stepFoldDecode, &stepFoldNocap, &replayState, &qsaArraysAllEqual, &HEADER };
    try mlx.requireGpu();
    const qgdn = @This();
    const allocator = testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x6D4F01D);
    const rnd = prng.random();

    const g: Geometry = .{ .hk = 2, .hv = 4, .dk = 128, .dv = 128 };
    const c: c_int = 2 * g.hk * g.dk + g.hv * g.dv;
    const randArr = struct {
        fn f(a: std.mem.Allocator, r: std.Random, st: mlx.mlx_stream, shape: []const c_int, dt: mlx.mlx_dtype, scale: f32, off: f32) !mlx.mlx_array {
            var n: usize = 1;
            for (shape) |d| n *= @intCast(d);
            if (dt == .bfloat16) {
                const b16 = try a.alloc(u16, n);
                defer a.free(b16);
                for (b16) |*v| {
                    const bits: u32 = @bitCast((r.float(f32) - 0.5) * scale + off);
                    v.* = @truncate((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
                }
                _ = st;
                return mlx.mlx_array_new_data(b16.ptr, shape.ptr, @intCast(shape.len), .bfloat16);
            }
            const buf = try a.alloc(f32, n);
            defer a.free(buf);
            for (buf) |*v| v.* = (r.float(f32) - 0.5) * scale + off;
            _ = st;
            return mlx.mlx_array_new_data(buf.ptr, shape.ptr, @intCast(shape.len), .float32);
        }
    }.f;

    const s = mlx.engine.stream();
    const dt_arms = [_][2]mlx.mlx_dtype{
        .{ .bfloat16, .float32 }, // live --qwen-gdn 16 (bf16 state, f32 decay gate)
        .{ .bfloat16, .bfloat16 },
        .{ .float32, .float32 },
    };
    {
        const scope = mlx.engine.enter(s);
        defer scope.end();
        const q_scale = try randArr(allocator, rnd, s, &.{}, .bfloat16, 0.1, 0.25);
        defer _ = mlx.mlx_array_free(q_scale);
        const k_scale = try randArr(allocator, rnd, s, &.{}, .bfloat16, 0.1, 0.5);
        defer _ = mlx.mlx_array_free(k_scale);
        const eps = try mlx.newFloat(1e-6);
        defer _ = mlx.mlx_array_free(eps);

        const conv_state = try randArr(allocator, rnd, s, &.{ 1, 3, c }, .bfloat16, 1.5, 0.0);
        defer _ = mlx.mlx_array_free(conv_state);
        const conv_w = try randArr(allocator, rnd, s, &.{ c, 4, 1 }, .bfloat16, 0.5, 0.0);
        defer _ = mlx.mlx_array_free(conv_w);
        const a_log = try randArr(allocator, rnd, s, &.{g.hv}, .float32, 1.0, -1.0);
        defer _ = mlx.mlx_array_free(a_log);
        const dt_bias = try randArr(allocator, rnd, s, &.{g.hv}, .bfloat16, 0.5, 0.0);
        defer _ = mlx.mlx_array_free(dt_bias);
        const norm_w = try randArr(allocator, rnd, s, &.{g.dv}, .bfloat16, 0.5, 1.0);
        defer _ = mlx.mlx_array_free(norm_w);
        const ssm_state_bf16 = try randArr(allocator, rnd, s, &.{ 1, g.hv, g.dv, g.dk }, .bfloat16, 0.5, 0.0);
        defer _ = mlx.mlx_array_free(ssm_state_bf16);
        const ssm_state_f32 = try randArr(allocator, rnd, s, &.{ 1, g.hv, g.dv, g.dk }, .float32, 0.5, 0.0);
        defer _ = mlx.mlx_array_free(ssm_state_f32);
        const qkv1 = try randArr(allocator, rnd, s, &.{ 1, 1, c }, .bfloat16, 1.5, 0.0);
        defer _ = mlx.mlx_array_free(qkv1);
        const a1 = try randArr(allocator, rnd, s, &.{ 1, 1, g.hv }, .bfloat16, 1.0, 0.0);
        defer _ = mlx.mlx_array_free(a1);
        const b1 = try randArr(allocator, rnd, s, &.{ 1, 1, g.hv }, .bfloat16, 1.0, 0.0);
        defer _ = mlx.mlx_array_free(b1);
        const z1 = try randArr(allocator, rnd, s, &.{ 1, 1, g.hv * g.dv }, .bfloat16, 2.0, 0.0);
        defer _ = mlx.mlx_array_free(z1);
        const t_lens = [_]c_int{ 2, 3, 4, 9 };
        var qkv_t: [t_lens.len]mlx.mlx_array = @splat(mlx.mlx_array_new());
        defer for (qkv_t) |v| {
            if (v.ctx != null) _ = mlx.mlx_array_free(v);
        };
        var a_t: [t_lens.len]mlx.mlx_array = @splat(mlx.mlx_array_new());
        defer for (a_t) |v| {
            if (v.ctx != null) _ = mlx.mlx_array_free(v);
        };
        var b_t: [t_lens.len]mlx.mlx_array = @splat(mlx.mlx_array_new());
        defer for (b_t) |v| {
            if (v.ctx != null) _ = mlx.mlx_array_free(v);
        };
        var z_t: [t_lens.len]mlx.mlx_array = @splat(mlx.mlx_array_new());
        defer for (z_t) |v| {
            if (v.ctx != null) _ = mlx.mlx_array_free(v);
        };
        for (t_lens, 0..) |t_len, ti| {
            qkv_t[ti] = try randArr(allocator, rnd, s, &.{ 1, t_len, c }, .bfloat16, 1.5, 0.0);
            a_t[ti] = try randArr(allocator, rnd, s, &.{ 1, t_len, g.hv }, .bfloat16, 1.0, 0.0);
            b_t[ti] = try randArr(allocator, rnd, s, &.{ 1, t_len, g.hv }, .bfloat16, 1.0, 0.0);
            z_t[ti] = try randArr(allocator, rnd, s, &.{ 1, t_len, g.hv * g.dv }, .bfloat16, 2.0, 0.0);
        }

        const nts: []const c_int = &.{ 512, 256 };
        for (nts) |nt| {
            gdn_decode.fold_nocap_nt_override = nt;
            defer gdn_decode.fold_nocap_nt_override = null;
            for (dt_arms) |dts| {
                const st_dt = dts[0];
                const gate_dt = dts[1];
                for ([_]bool{ false, true }) |swish| {
                    if (nt == 256 and swish) continue;
                    const ssm_state = if (st_dt == .bfloat16) ssm_state_bf16 else ssm_state_f32;

                    // S=1 decode fold vs step + gdnNormGateFused
                    {
                        const qkv = qkv1;
                        const a_in = a1;
                        const b_in = b1;
                        const z = z1;
                        const in = Inputs{ .qkv = qkv, .a = a_in, .b = b_in, .conv_state = conv_state, .ssm_state = ssm_state, .conv_w = conv_w, .A_log = a_log, .dt_bias = dt_bias, .q_scale = q_scale, .k_scale = k_scale, .gate_dtype = gate_dt };

                        var ref = (try step(g, 1, in, false, s)) orelse return error.GdnStepDeclined;
                        defer ref.deinit();
                        const ref_gated = (try qgdn.gdnNormGateFused(s, ref.y, z, 0, g.hv * g.dv, norm_w, eps, swish, g.hv, g.dv, 1, 1)) orelse return error.GdnNormGateDeclined;
                        defer _ = mlx.mlx_array_free(ref_gated);
                        var got = (try stepFoldDecode(g, in, z, norm_w, eps, swish, s)) orelse return error.GdnFoldDecodeDeclined;
                        defer got.deinit();

                        try expectPairsAllEqual(&.{ .{ ref_gated, got.gated }, .{ ref.conv_state, got.conv_state }, .{ ref.ssm_state, got.ssm_state } }, s);
                    }

                    // S=2,3,4,9 verify nocap fold vs step(nocap) + gdnNormGateFused + concat2 + replayState
                    for (t_lens, 0..) |t_len, ti| {
                        const qkv = qkv_t[ti];
                        const a_in = a_t[ti];
                        const b_in = b_t[ti];
                        const z = z_t[ti];
                        const in = Inputs{ .qkv = qkv, .a = a_in, .b = b_in, .conv_state = conv_state, .ssm_state = ssm_state, .conv_w = conv_w, .A_log = a_log, .dt_bias = dt_bias, .q_scale = q_scale, .k_scale = k_scale, .gate_dtype = gate_dt };

                        var ref = (try step(g, t_len, in, false, s)) orelse return error.GdnStepDeclined;
                        defer ref.deinit();
                        const ref_gated = (try qgdn.gdnNormGateFused(s, ref.y, z, 0, g.hv * g.dv, norm_w, eps, swish, g.hv, g.dv, 1, t_len)) orelse return error.GdnNormGateDeclined;
                        defer _ = mlx.mlx_array_free(ref_gated);
                        var ref_cin = mlx.mlx_array_new();
                        defer _ = mlx.mlx_array_free(ref_cin);
                        const parts = [_]mlx.mlx_array{ conv_state, qkv };
                        const pvec = mlx.mlx_vector_array_new_data(&parts, 2);
                        defer _ = mlx.mlx_vector_array_free(pvec);
                        try mlx.check(mlx.mlx_concatenate_axis(&ref_cin, pvec, 1, s));

                        var got = (try stepFoldNocap(g, t_len, in, z, norm_w, eps, swish, s)) orelse return error.GdnFoldNocapDeclined;
                        defer got.deinit();

                        try expectPairsAllEqual(&.{ .{ ref_gated, got.gated }, .{ ref.conv_state, got.conv_state }, .{ ref.ssm_state, got.ssm_state }, .{ ref_cin, got.conv_input } }, s);

                        // Partial-accept rollback via replayState matches cap-step state_seq[1] bit-for-bit.
                        if (t_len == 4 and nt == 512 and !swish) {
                            var cap_ref = (try step(g, t_len, in, true, s)) orelse return error.GdnStepDeclined;
                            defer cap_ref.deinit();
                            var pre_copy = mlx.mlx_array_new();
                            errdefer _ = mlx.mlx_array_free(pre_copy);
                            try mlx.check(mlx.mlx_array_set(&pre_copy, ssm_state));
                            var rep: Replay = .{};
                            defer rep.deinit();
                            try rep.hold(pre_copy, g, in);
                            pre_copy = .{ .ctx = null };
                            const replayed = try replayState(rep, got.conv_input, 2, s);
                            defer _ = mlx.mlx_array_free(replayed);
                            var want_s2 = mlx.mlx_array_new();
                            defer _ = mlx.mlx_array_free(want_s2);
                            try mlx.check(mlx.mlx_slice(&want_s2, cap_ref.state_seq, &.{ 1, 0, 0, 0, 0 }, 5, &.{ 2, 1, g.hv, g.dv, g.dk }, 5, &.{ 1, 1, 1, 1, 1 }, 5, s));
                            var want_s2_4d = mlx.mlx_array_new();
                            defer _ = mlx.mlx_array_free(want_s2_4d);
                            try mlx.check(mlx.mlx_reshape(&want_s2_4d, want_s2, &.{ 1, g.hv, g.dv, g.dk }, 4, s));
                            try testing.expect(try qsaArraysAllEqual(want_s2_4d, replayed, s));
                        }
                    }
                }
            }
        }
    }
}

test "qwen4 sigmoid_bf16_exact: exhaustive 65536/65536 BF16 0-ULP parity vs stock mlx_sigmoid" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();

    var all_bits: [65536]u16 = undefined;
    for (&all_bits, 0..) |*dst, i| dst.* = @intCast(i);
    const x = try mlx.newData(&all_bits, &.{65536}, .bfloat16);
    defer _ = mlx.mlx_array_free(x);

    var ref = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ref);
    try mlx.check(mlx.mlx_sigmoid(&ref, x, s));

    const in_names = [_][*:0]const u8{"in"};
    const out_names = [_][*:0]const u8{"out"};
    const in_vec = mlx.mlx_vector_string_new_data(&in_names, 1);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&out_names, 1);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const k = mlx.mlx_fast_metal_kernel_new(
        "sushi_qwen4_sigmoid_bf16_oracle",
        in_vec,
        out_vec,
        arch_msl.qgdn.SIGMOID_BF16_ORACLE_SOURCE,
        arch_msl.qgdn.SIGMOID_BF16_HEADER,
        true,
        false,
    );
    defer _ = mlx.mlx_fast_metal_kernel_free(k);
    const cfg = mlx.mlx_fast_metal_kernel_config_new();
    defer _ = mlx.mlx_fast_metal_kernel_config_free(cfg);
    try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(cfg, &[_]c_int{65536}, 1, .bfloat16));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(cfg, 65536, 1, 1));
    try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(cfg, 256, 1, 1));
    const inputs_arr = [_]mlx.mlx_array{x};
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, 1);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, k, inputs_vec, cfg, s));
    var got = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(got);
    try mlx.check(mlx.mlx_vector_array_get(&got, outputs_vec, 0));

    try mlx.check(mlx.mlx_array_eval(ref));
    try mlx.check(mlx.mlx_array_eval(got));
    const ref_u16 = (mlx.mlx_array_data_bfloat16(ref) orelse return error.InvalidDtype)[0..65536];
    const got_u16 = (mlx.mlx_array_data_bfloat16(got) orelse return error.InvalidDtype)[0..65536];
    for (0..65536) |i| {
        const u: u16 = @intCast(i);
        const is_nan = (u & 0x7FFF) > 0x7F80;
        if (is_nan) {
            try std.testing.expect((got_u16[i] & 0x7FFF) > 0x7F80);
            try std.testing.expect((ref_u16[i] & 0x7FFF) > 0x7F80);
        } else {
            try std.testing.expectEqual(ref_u16[i], got_u16[i]);
        }
    }
}

test "qwen4 gdnNormGateFused: 4-heads/TG non-mul-4 hv, unaligned z_off, and dv!=128 scalar fallback match composed 0-ULP" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    gdn_decode_fused_override = true;
    defer gdn_decode_fused_override = null;
    gdn_prefill_fused_override = true;
    defer gdn_prefill_fused_override = null;

    var prng = std.Random.DefaultPrng.init(0x94D0_1730);
    const rnd = prng.random();
    const eps: f32 = 1e-6;
    const eps_arr = mlx.mlx_array_new_float(eps);
    defer _ = mlx.mlx_array_free(eps_arr);

    const Case = struct { hv: c_int, dv: c_int, seq: c_int, z_off: c_int };
    const cases = [_]Case{
        .{ .hv = 1, .dv = 128, .seq = 1, .z_off = 0 },
        .{ .hv = 3, .dv = 128, .seq = 4, .z_off = 3 },
        .{ .hv = 5, .dv = 128, .seq = 20, .z_off = 8 },
        .{ .hv = 6, .dv = 64, .seq = 3, .z_off = 4 },
    };
    for (cases) |c| {
        const value_dim = c.hv * c.dv;
        const z_stride = c.z_off + value_dim + 7;
        const y_shape = [_]c_int{ 1, c.seq, c.hv, c.dv };
        const z_shape = [_]c_int{ 1, c.seq, z_stride };
        const w_shape = [_]c_int{c.dv};
        const y = try attn256RandBf16Scaled(rnd, &y_shape, 8.0, s);
        defer _ = mlx.mlx_array_free(y);
        const raw = try attn256RandBf16Scaled(rnd, &z_shape, 12.0, s);
        defer _ = mlx.mlx_array_free(raw);
        const norm_w = try attn256RandBf16(rnd, &w_shape, s);
        defer _ = mlx.mlx_array_free(norm_w);

        var normed = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(normed);
        try mlx.check(mlx.mlx_fast_rms_norm(&normed, y, norm_w, eps, s));
        const z_flat = try sliceLastDim(raw, c.z_off, c.z_off + value_dim, s);
        defer _ = mlx.mlx_array_free(z_flat);
        var z_heads = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(z_heads);
        try mlx.check(mlx.mlx_reshape(&z_heads, z_flat, &y_shape, 4, s));
        var sig = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sig);
        try mlx.check(mlx.mlx_sigmoid(&sig, z_heads, s));

        for ([_]bool{ false, true }) |swish| {
            const fused = (try gdnNormGateFused(s, y, raw, c.z_off, z_stride, norm_w, eps_arr, swish, c.hv, c.dv, 1, c.seq)) orelse return error.FusedDeclined;
            defer _ = mlx.mlx_array_free(fused);
            var gated = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(gated);
            if (swish) {
                var act = mlx.mlx_array_new();
                defer _ = mlx.mlx_array_free(act);
                try mlx.check(mlx.mlx_multiply(&act, z_heads, sig, s));
                try mlx.check(mlx.mlx_multiply(&gated, act, normed, s));
            } else {
                try mlx.check(mlx.mlx_multiply(&gated, normed, sig, s));
            }
            var ref = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ref);
            try mlx.check(mlx.mlx_reshape(&ref, gated, &[_]c_int{ 1, c.seq, value_dim }, 3, s));
            try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(fused, ref, s));
        }
    }

    // Exercise 2-byte-aligned row-contiguous sliced `z` base pointer (`z_off == 0`, `z_stride % 4 == 0`,
    // element offset == 1 into backing buffer) so base pointer alignment guard is directly tested.
    {
        const hv: c_int = 3;
        const dv: c_int = 128;
        const value_dim = hv * dv;
        const y = try attn256RandBf16Scaled(rnd, &[_]c_int{ 1, 1, hv, dv }, 8.0, s);
        defer _ = mlx.mlx_array_free(y);
        const raw = try attn256RandBf16Scaled(rnd, &[_]c_int{ 1, 1, value_dim + 2 }, 12.0, s);
        defer _ = mlx.mlx_array_free(raw);
        const z_unaligned = try sliceLastDim(raw, 1, 1 + value_dim, s);
        defer _ = mlx.mlx_array_free(z_unaligned);
        const norm_w = try attn256RandBf16(rnd, &[_]c_int{dv}, s);
        defer _ = mlx.mlx_array_free(norm_w);

        const fused = (try gdnNormGateFused(s, y, z_unaligned, 0, value_dim, norm_w, eps_arr, false, hv, dv, 1, 1)) orelse return error.FusedDeclined;
        defer _ = mlx.mlx_array_free(fused);
        const ref = (try gdnNormGateFused(s, y, raw, 1, value_dim + 2, norm_w, eps_arr, false, hv, dv, 1, 1)) orelse return error.FusedDeclined;
        defer _ = mlx.mlx_array_free(ref);
        try std.testing.expectEqual(@as(f32, 0.0), try attn256MaxDiff(fused, ref, s));
    }
}

test "qwen4 gdn_norm_gate microbench (SUSHI_QWEN4_MICROBENCH=1)" {
    if (!@import("../io_util.zig").diagEnvOn("SUSHI_QWEN4_MICROBENCH")) return;
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    const io = std.testing.io;
    gdn_decode_fused_override = true;
    defer gdn_decode_fused_override = null;
    gdn_prefill_fused_override = true;
    defer gdn_prefill_fused_override = null;

    var prng = std.Random.DefaultPrng.init(0x6D0B_ECE1);
    const rnd = prng.random();
    const hv: c_int = 48;
    const dv: c_int = 128;
    const value_dim = hv * dv;
    const eps: f32 = 1e-6;
    const eps_arr = mlx.mlx_array_new_float(eps);
    defer _ = mlx.mlx_array_free(eps_arr);
    const norm_w = try attn256RandBf16(rnd, &[_]c_int{dv}, s);
    defer _ = mlx.mlx_array_free(norm_w);

    const rows_list = [_]c_int{ 1, 8, 32, 512, 2048 };
    for (rows_list) |m| {
        const y = try attn256RandBf16Scaled(rnd, &[_]c_int{ 1, m, hv, dv }, 4.0, s);
        defer _ = mlx.mlx_array_free(y);
        const z = try attn256RandBf16Scaled(rnd, &[_]c_int{ 1, m, value_dim }, 4.0, s);
        defer _ = mlx.mlx_array_free(z);
        try mlx.check(mlx.mlx_array_eval(y));
        try mlx.check(mlx.mlx_array_eval(z));

        const reps: usize = if (m <= 32) 64 else 16;
        // Warmup both arms.
        {
            const w0 = (try gdnNormGateFused(s, y, z, 0, value_dim, norm_w, eps_arr, false, hv, dv, 1, m)) orelse return error.FusedDeclined;
            defer _ = mlx.mlx_array_free(w0);
            try mlx.check(mlx.mlx_array_eval(w0));
        }
        // Interleaved A/B/B/A timings (A = composed rms_norm+sigmoid+mul, B = upgraded sushi_gdn_normgate).
        var a_ns: u64 = 0;
        var b_ns: u64 = 0;
        for ([_]u8{ 0, 1, 1, 0 }) |arm| {
            const t0 = @import("../io_util.zig").Stopwatch.init(io);
            for (0..reps) |_| {
                if (arm == 0) {
                    var n = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(n);
                    try mlx.check(mlx.mlx_fast_rms_norm(&n, y, norm_w, eps, s));
                    var zh = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(zh);
                    try mlx.check(mlx.mlx_reshape(&zh, z, &[_]c_int{ 1, m, hv, dv }, 4, s));
                    var sig = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(sig);
                    try mlx.check(mlx.mlx_sigmoid(&sig, zh, s));
                    var g = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(g);
                    try mlx.check(mlx.mlx_multiply(&g, n, sig, s));
                    try mlx.check(mlx.mlx_array_eval(g));
                } else {
                    const out = (try gdnNormGateFused(s, y, z, 0, value_dim, norm_w, eps_arr, false, hv, dv, 1, m)) orelse return error.FusedDeclined;
                    defer _ = mlx.mlx_array_free(out);
                    try mlx.check(mlx.mlx_array_eval(out));
                }
            }
            const dt = t0.read();
            if (arm == 0) a_ns += dt else b_ns += dt;
        }
        const a_us = @as(f64, @floatFromInt(a_ns)) / @as(f64, @floatFromInt(2 * reps)) / 1000.0;
        const b_us = @as(f64, @floatFromInt(b_ns)) / @as(f64, @floatFromInt(2 * reps)) / 1000.0;
        log.info("[qwen4-ubench] gdn_norm_gate m={d:4} composed={d:7.2}us fused={d:7.2}us speedup={d:5.2}x\n", .{ m, a_us, b_us, a_us / @max(b_us, 0.001) });
    }
}
