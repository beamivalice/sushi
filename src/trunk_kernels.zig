// Kernels, scalar/table helpers, and dispatch telemetry extracted from trunk.zig.

const std = @import("std");
const shared_msl = @import("kernels/shared_msl.zig");
const mtp_mod = @import("mtp.zig");
const mlx = @import("mlx.zig");
const mrope = @import("mrope.zig");
const attn_kernels = @import("attn_kernels.zig");
const verify_qmm = @import("verify_qmm.zig");
const moe_router = @import("moe_router.zig");
const forward_diag = @import("forward_diag.zig");
const QsaCfgCache = attn_kernels.QsaCfgCache;
const ShapeKey = moe_router.ShapeKey;
const cachedScalarInt = verify_qmm.cachedScalarInt;
const model_mod = @import("model.zig");
const trunk = @import("trunk.zig");
const log = @import("log.zig");
const io_util_mod = @import("io_util.zig");
const ModelConfig = model_mod.ModelConfig;

// ── GatedDeltaNet fused Metal kernel ──
// Ported from mlx-lm/models/gated_delta.py: `_make_gated_delta_kernel(has_mask=False, vectorized=False)`.
// Processes the entire T-step delta recurrence in a single kernel dispatch, eliminating
// the per-token kernel-launch overhead that otherwise caps prefill at ~330 tok/s on
// Qwen 3.5/3.6 MoE. Template args (Dk, Dv, Hk, Hv) specialize the kernel; inputs carry
// the runtime shapes. State math runs in float32 for numerical stability regardless
// of the input/state storage dtype.
// The recurrence exists ONCE, specialized on two independent axes:
//
//   `vectorized` — where the forget gate lives. Flash-Next's GatedDeltaNet has one
//     scalar per (token, value head), so `g` is [B,T,Hv]. KDA (Kimi Delta
//     Attention, GLM) gates per KEY CHANNEL, so `g` is [B,T,Hv,Dk]
//     and each state element decays by its own factor. Mirrors mlx-lm's
//     `_make_gated_delta_kernel(vectorized=…)`, which parameterizes the same
//     three lines.
//
//   `capture_seq` — spec-decode support, used ONLY on the verify forward (small
//     T >= 2). Besides the FINAL state (`state_out`, written from registers like
//     the stock kernel) it records the state after every INTERMEDIATE timestep
//     into `state_seq` ([T-1, B, Hv, Dv, Dk]), so partial-accept rollback restores
//     the accepted position by SLICING — no re-forward of the accepted prefix (the
//     costly part on a 48-layer trunk). Decode and prefill never pay for it.
//     `seq_stride` = (B*Hv)*Dv*Dk = the per-timestep element stride into
//     `state_seq` (passed as a scalar, mirroring `T`).
//     Capture-tail trim (`proof/ssm-gdn/SsmRollback.lean`: `stock_trim`,
//     `trimmed_saving`): only rows `0..T-2` (`t + 1 < T`) are allocated and
//     written — a partial accept reads index `accepted <= T-2` (index `T-1` would
//     be a full accept, which keeps `state_out` via the normal flow), saving one
//     full recurrent state matrix per layer and avoiding a redundant global write.
pub const gdnKernelSource = shared_msl.trunk.gdnKernelSource;

/// One compiled kernel per (vectorized, capture_seq) pair. Each comptime
/// instantiation gets its own cache slot; the Metal name must differ per
/// variant or MLX hands back the wrong compiled function.
pub fn getGdnKernelFor(comptime vectorized: bool, comptime capture_seq: bool) !mlx.mlx_fast_metal_kernel {
    // The two `const`s are load-bearing: a struct declared inside a function
    // that captures NOTHING from the comptime parameters is memoized to ONE
    // type across every instantiation, so all four variants would share a
    // single cache slot and the first kernel compiled would be handed back for
    // the rest (a seq kernel answering a non-seq call = wrong output count).
    const Cache = struct {
        const is_vectorized = vectorized;
        const is_capture_seq = capture_seq;
        var kernel: ?mlx.mlx_fast_metal_kernel = null;
    };
    if (Cache.kernel) |k| return k;
    const input_names = if (capture_seq)
        [_][*:0]const u8{ "q", "k", "v", "g", "beta", "state_in", "T", "seq_stride" }
    else
        [_][*:0]const u8{ "q", "k", "v", "g", "beta", "state_in", "T" };
    const output_names = if (capture_seq)
        [_][*:0]const u8{ "y", "state_seq", "state_out" }
    else
        [_][*:0]const u8{ "y", "state_out" };
    const name = "gated_delta_step" ++
        (if (capture_seq) "_seq" else "") ++
        (if (vectorized) "_vec" else "");
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        name,
        in_vec,
        out_vec,
        gdnKernelSource(vectorized, capture_seq),
        "",
        true,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    Cache.kernel = kernel;
    return kernel;
}

pub fn getGdnKernel(vector_gate: bool) !mlx.mlx_fast_metal_kernel {
    return if (vector_gate) getGdnKernelFor(true, false) else getGdnKernelFor(false, false);
}

pub const SingleVerifyFeature = enum { routing, down_reduce, hc_graph };
/// The widest single-stream verify: `MAX_DEPTH` drafts and the round's first token.
pub const SINGLE_VERIFY_ROWS_MAX: c_int = mtp_mod.MAX_DEPTH + 1;
pub const SharedProjKind = enum { qmatmul, mtp_rows, verify_rows };

/// The encoder's view of the projections a forward runs: `record(ctx, w, x)` before each `x @ w` that goes
/// through `Trunk.qmatmul`, with `w` the loaded weight handle. Null outside the encoder.
pub const LinearTap = struct {
    ctx: *anyopaque,
    record: *const fn (ctx: *anyopaque, w: mlx.mlx_array, x: mlx.mlx_array) void,
};

pub fn sharedGateRowsEligibleFor(widths: []const c_int, max_rows: c_int) bool {
    if (widths.len < 2 or widths.len > max_rows) return false;
    var total: c_int = 0;
    for (widths) |width| {
        if (width < 1 or width > SINGLE_VERIFY_ROWS_MAX) return false;
        total += width;
    }
    return total <= max_rows;
}

/// This checkpoint's YaRN spectrum: the config's rope geometry (theta, the
/// rotating slice, the pre-trained window) resolved into `mrope.Yarn`, the one
/// implementation of HF's `_compute_yarn_parameters` in the engine. Only
/// meaningful when `config.rope_yarn`.
pub fn yarnSpec(config: *const ModelConfig) mrope.Yarn {
    return .{
        .theta = config.rope_theta,
        .factor = config.yarn_factor,
        .orig_max = config.yarn_orig_max_pos,
        .rotary_dim = config.yarnRotaryDim(),
        .beta_fast = config.yarn_beta_fast,
        .beta_slow = config.yarn_beta_slow,
        .truncate = config.yarn_truncate,
    };
}

/// The mscale the host cos/sin tables are multiplied by: HF's `attention_factor`
/// when the checkpoint scales its rope, 1.0 (a no-op) when it does not.
pub fn yarnMscale(config: *const ModelConfig) f64 {
    return if (config.rope_yarn) config.yarn_attention_factor else 1.0;
}

/// HF `_compute_yarn_parameters` → the per-dim RoPE DENOMINATOR array (`freqs`)
/// that mlx_fast_rope consumes: mlx computes angle = position / freqs[i], so we
/// return 1/inv_freq where inv_freq is the YaRN-corrected inverse frequency.
/// `out.len` must equal the rotary half-dim (= int(head_dim * partial) / 2).
/// Pure f64 math (no MLX) so it unit-tests directly against reference values.
/// The spectrum itself lives in `mrope.Yarn` — shared with the host cos/sin
/// tables, which need inv_freq and not the reciprocal — so the device and host
/// rope paths can never drift apart. `truncate` is the HF flag (an omitted
/// flag means true).
pub fn computeYarnFreqs(
    out: []f64,
    head_dim: u32,
    partial: f32,
    base: f64,
    factor: f64,
    beta_fast: f64,
    beta_slow: f64,
    orig_max: u32,
    truncate: bool,
) void {
    const spec = mrope.Yarn{
        .theta = base,
        .factor = factor,
        .orig_max = orig_max,
        .rotary_dim = @intFromFloat(@floor(@as(f64, @floatFromInt(head_dim)) * @as(f64, partial))),
        .beta_fast = beta_fast,
        .beta_slow = beta_slow,
        .truncate = truncate,
    };
    spec.invFreq(out);
    for (out) |*v| v.* = 1.0 / v.*;
}

pub fn rowsOf(x: mlx.mlx_array) u64 {
    const sh = mlx.getShape(x);
    var n: u64 = 1;
    for (sh[0..sh.len -| 1]) |d| n *= @intCast(d);
    return n;
}

pub const diagEnvOn = io_util_mod.diagEnvOn;
pub const diagEnvOnCached = io_util_mod.diagEnvOnCached;
pub const QkAngleSlot = struct {
    offset: c_int = -1,
    rd: c_int = 0,
    rows: c_int = 0,
    mscale: f32 = 1.0,
    arr: mlx.mlx_array = .{ .ctx = null },
};

// ── Fused decode QK-norm+RoPE (mlxfast 9e06de6 class) ──
//
// At decode the chain q/k reshape → per-head RMSNorm → transpose → RoPE
// (→ YaRN mscale on scaled layers) is strictly serial — SDPA needs its
// output and nothing overlaps it — and costs 4-6 dispatches per layer for a
// few KB of work. One 32-thread-per-head kernel does all of it. cos/sin are
// never re-derived: a per-token PROBE row (ones|zeros through the stock
// `mlx_fast_rope` at the token's offset) extracts the exact floats the stock
// kernel would use, cached per rope family for the forward (2 probe
// dispatches replace ~160 removed ones). Bit-identity with the composed
// chain is the acceptance bar (`qk norm rope fused` parity tests).

/// Multi-position variant: [rows * rd] f32, row p = the cos|sin row at
/// position `offset + p` — the probe is a [1,1,rows,rd] stack of ones|zeros
/// rows, so `mlx_fast_rope` stamps each row at its own position exactly as it
/// would the real tensor.
///
/// `mscale` multiplies the rows (YaRN's attention factor; 1.0 leaves the probe
/// exactly as the stock kernel computed it). Both halves of a rotary pair tile
/// the same frequency, so scaling the rows scales the rotation of the pair —
/// the same product the reference gets from `cos*af, sin*af`.
pub fn ropeAngleRows(
    s: mlx.mlx_stream,
    rd: c_int,
    base: mlx.mlx_optional_float,
    freqs: mlx.mlx_array,
    offset: c_int,
    rows: c_int,
    allocator: std.mem.Allocator,
    mscale: f32,
) !mlx.mlx_array {
    const n: usize = @intCast(rd);
    const nrows: usize = @intCast(rows);
    const buf = try allocator.alloc(f32, n * nrows);
    defer allocator.free(buf);
    for (buf, 0..) |*v, i| v.* = if ((i % n) < n / 2) 1.0 else 0.0;
    const shape = [_]c_int{ 1, 1, rows, rd };
    const probe = try mlx.newData(buf.ptr, &shape, .float32);
    defer _ = mlx.mlx_array_free(probe);
    var rotated = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(rotated);
    try mlx.check(mlx.mlx_fast_rope(&rotated, probe, rd, false, base, 1.0, offset, freqs, s));
    if (mscale == 1.0) {
        var flat = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(flat);
        const flat_shape = [_]c_int{rows * rd};
        try mlx.check(mlx.mlx_reshape(&flat, rotated, &flat_shape, 1, s));
        return flat;
    }
    // `defer`, not `errdefer`: the reshape below is a view, so the handle is ours to drop on the
    // success path too (an errdefer leaked one array per decode tick to the MTLSharedEvent cap).
    var scaled = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(scaled);
    const ms = try mlx.newFloat(mscale);
    defer _ = mlx.mlx_array_free(ms);
    try mlx.check(mlx.mlx_multiply(&scaled, rotated, ms, s));
    var flat = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(flat);
    const flat_shape = [_]c_int{rows * rd};
    try mlx.check(mlx.mlx_reshape(&flat, scaled, &flat_shape, 1, s));
    return flat;
}

pub const GDN_KERNEL_HEADER = shared_msl.trunk.GDN_KERNEL_HEADER;

// ── Fused SwiGLU: silu(gate) * up in one dispatch ──
// Exact bit-level lookup over all 65536 bf16/f16 sigmoid patterns (128 KB resident),
// matching the 3-op sigmoid+multiply+multiply chain bit-for-bit.
pub const SWIGLU_SOURCE = shared_msl.trunk.SWIGLU_SOURCE;

/// The sigmoid of every 16-bit pattern of `dt`, made once a process on each side: an array belongs to the side that
/// made it (MLX's streams or the engine's). Shares one `SideCache` with `affine_int8_nax` so Cooler pre-warm and
/// `side_cache.dropAll(1)` manage both `sushi_swiglu` and fused `SwiGLU -> int8` together.
pub fn swigluSigTable(s: mlx.mlx_stream, dt: mlx.mlx_dtype, allocator: std.mem.Allocator) !mlx.mlx_array {
    return @import("affine_int8_nax.zig").swigluSigTable(s, dt, allocator);
}

var swiglu_kernel: ?mlx.mlx_fast_metal_kernel = null;
var swiglu_engaged: bool = false;

fn swigluFusedEnabled() bool {
    return trunk.swiglu_fused_override orelse true;
}

fn getSwigluKernel() !mlx.mlx_fast_metal_kernel {
    if (swiglu_kernel) |k| return k;
    const input_names = [_][*:0]const u8{ "gate", "up", "sigtab", "N_size" };
    const output_names = [_][*:0]const u8{"y"};
    const in_vec = mlx.mlx_vector_string_new_data(&input_names, input_names.len);
    defer _ = mlx.mlx_vector_string_free(in_vec);
    const out_vec = mlx.mlx_vector_string_new_data(&output_names, output_names.len);
    defer _ = mlx.mlx_vector_string_free(out_vec);
    const kernel = mlx.mlx_fast_metal_kernel_new(
        "sushi_swiglu",
        in_vec,
        out_vec,
        SWIGLU_SOURCE,
        "",
        true,
        false,
    );
    if (kernel.ctx == null) return error.MetalKernelCompileFailed;
    swiglu_kernel = kernel;
    return kernel;
}

const SwigluCfgKey = struct { shape: ShapeKey, dtype: mlx.mlx_dtype };
var swiglu_cfgs = QsaCfgCache(SwigluCfgKey, 1){};

/// `silu(gate) * up`, elementwise, one dispatch. Null → caller keeps the chain.
/// Exact by construction (bit-level sigmoid table), so callers outside this
/// file (tts.zig's talker/code-predictor MLPs) reuse it rather than growing a
/// second kernel.
pub fn fusedSwiGLU(s: mlx.mlx_stream, gate: mlx.mlx_array, up: mlx.mlx_array) !?mlx.mlx_array {
    if (!swigluFusedEnabled()) return null;
    const dt = mlx.mlx_array_dtype(gate);
    if (dt != mlx.mlx_array_dtype(up)) return null;
    // FLOAT32 IS DECLINED ON PURPOSE. MLX ships its own kernels in a metallib
    // built with a different Metal math mode than the one `metal_kernel` JITs
    // custom sources with (CompileOptions defaults to MathMode::Safe, and
    // mlx-c exposes no way to ask for another), so an f32 `1 / (1 + exp(..))`
    // lands 1-2 ulps away from the stock sigmoid's. That is invisible in bf16
    // and f16 — both round the result far below the difference, and the test
    // pins them — but it is real in f32, and a fused path that is exact for
    // some dtypes and not others is worse than one that declines.
    if (dt != .bfloat16 and dt != .float16) return null;
    const gsh = mlx.getShape(gate);
    const ush = mlx.getShape(up);
    // No broadcasting: the gated MLP always pairs equal shapes, and a mismatch
    // here would silently read out of bounds rather than fail.
    if (gsh.len != ush.len or gsh.len == 0 or gsh.len > 5) return null;
    var n: i64 = 1;
    for (gsh, ush) |a, b| {
        if (a != b) return null;
        n *= a;
    }
    if (n <= 0 or n > std.math.maxInt(c_int)) return null;
    const ni: c_int = @intCast(n);

    const tg: c_int = @min(@as(c_int, 256), @max(@as(c_int, 32), @divTrunc(ni + 31, 32) * 32));
    const key = SwigluCfgKey{ .shape = ShapeKey.from(gsh), .dtype = dt };
    const swiglu_cfg = blk: {
        if (swiglu_cfgs.get(key)) |hit| break :blk hit[0];
        const config = mlx.mlx_fast_metal_kernel_config_new();
        errdefer _ = mlx.mlx_fast_metal_kernel_config_free(config);
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_output_arg(config, gsh.ptr, gsh.len, dt));
        // Grid is rounded UP to the threadgroup so the launch is uniform; the
        // kernel's own bound check drops the tail threads.
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_grid(config, @divTrunc(ni + tg - 1, tg) * tg, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_set_thread_group(config, tg, 1, 1));
        try mlx.check(mlx.mlx_fast_metal_kernel_config_add_template_arg_dtype(config, "T", dt));
        swiglu_cfgs.put(key, .{config});
        break :blk config;
    };

    const sigtab = try swigluSigTable(s, dt, std.heap.c_allocator);
    const n_owned = mlx.engine.isStream(s);
    const n_arr = if (n_owned) try mlx.newInt(ni) else try cachedScalarInt(ni);
    defer if (n_owned) {
        _ = mlx.mlx_array_free(n_arr);
    };
    const inputs_arr = [_]mlx.mlx_array{ gate, up, sigtab, n_arr };
    const inputs_vec = mlx.mlx_vector_array_new_data(&inputs_arr, inputs_arr.len);
    defer _ = mlx.mlx_vector_array_free(inputs_vec);
    const kernel = try getSwigluKernel();
    var outputs_vec = mlx.mlx_vector_array_new();
    defer _ = mlx.mlx_vector_array_free(outputs_vec);
    try mlx.check(mlx.mlx_fast_metal_kernel_apply(&outputs_vec, kernel, inputs_vec, swiglu_cfg, s));
    if (mlx.mlx_vector_array_size(outputs_vec) != 1) return error.MetalKernelBadOutputCount;
    var y = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(y);
    try mlx.check(mlx.mlx_vector_array_get(&y, outputs_vec, 0));
    if (!swiglu_engaged) {
        swiglu_engaged = true;
        log.info("[mlp] fused SwiGLU kernel engaged: n={d} tg={d}\n", .{ ni, tg });
    }
    return y;
}

/// Extra per-MoE-layer elementwise dispatches injected by the sizing probe
/// (`SUSHI_DISPATCH_PROBE`). 0 = off, which is every non-diagnostic run.
var dispatch_probe_cached: ?usize = null;
pub fn dispatchProbeCount() usize {
    if (dispatch_probe_cached) |v| return v;
    const raw = std.c.getenv("SUSHI_DISPATCH_PROBE");
    const n: usize = if (raw) |r| std.fmt.parseInt(usize, std.mem.sliceTo(r, 0), 10) catch 0 else 0;
    dispatch_probe_cached = n;
    return n;
}

pub fn decodeProfReport() void {
    const n = forward_diag.shared().decode_prof.calls;
    if (n == 0) return;
    const per = struct {
        fn ms(ns: u64, calls: u64) f64 {
            return @as(f64, @floatFromInt(ns)) / @as(f64, @floatFromInt(calls)) / 1.0e6;
        }
    };
    const e = per.ms(forward_diag.shared().decode_prof.embed_ns, n);
    const a = per.ms(forward_diag.shared().decode_prof.attn_ns, n);
    const m = per.ms(forward_diag.shared().decode_prof.mlp_ns, n);
    const l = per.ms(forward_diag.shared().decode_prof.lmhead_ns, n);
    const mr = per.ms(forward_diag.shared().decode_prof.moe_router_ns, n);
    const mx_ = per.ms(forward_diag.shared().decode_prof.moe_experts_ns, n);
    const ms_ = per.ms(forward_diag.shared().decode_prof.moe_shared_ns, n);
    log.info("[decode-prof] n={d} serial/tok={d:.2}ms  embed={d:.2} attn={d:.2} mlp={d:.2} lmhead={d:.2} ms | moe: router={d:.2} experts={d:.2} shared={d:.2} ms\n", .{ n, e + a + m + l, e, a, m, l, mr, mx_, ms_ });
    forward_diag.shared().decode_prof = .{};
}
