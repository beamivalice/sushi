//! Arch-neutral Sushi Cooler recurrent-depth loop ops:
//! - Fused mixed-precision LoRA (`loraDown`, `loraDownStream`, `loraUpAdd`, `loraUpAddInto`,
//!   `loraAdd`, `loraAddInto`, `loraUpAddRowMajor`, `loraAddRowMajor`, `loraUpPairSwiglu`,
//!   `loraUpPairSwigluStacked`, `loraUpAddRmsNorm`, `loraAddExpand`,
//!   `loraUpAddRope`, `loraUpAddRopeInto`) with
//!   zero `astype(x -> f32)`, zero hot-path transposes, and optional 0-B in-place writes over `base`.
//! - Fused workspace entry (`entryNormConcat` -> `loraDownStream` -> `entryUpMix`/`entryUpMixInto`,
//!   `entryApply`/`entryApplyInto`): single-pass vectorized RMS + `stats`, zero `delta` DRAM buffer,
//!   zero RMS recomputation, optional direct-destination writes with zero intermediate output allocation.
//! - Fused cross-pass mix (`rmsNormOnePlus` -> `loraDownStream` -> `cross_up_mix`, `crossMix`,
//!   `crossMixInto`): 3 dispatches, 0 transposes/copies, optional 0-B in-place write over `h_cur`.
//! - Single-pass vectorized masked `loopCdHidden`/`loopCdHiddenInto` and `loopCdHiddenMode`/`loopCdHiddenModeInto`
//!   with host short-circuit and optional direct-destination writes.
//! Every custom kernel resolves strictly to 10 precompiled `fc_dtype` functions in `sushi.metallib`
//! with zero runtime Metal compilation and bit-exact `L = 1..32` joined-row parity vs solo `L = 1`.

const std = @import("std");
const msl = @import("../kernels/msl/loop_ops.zig");
const mlx = @import("../tensor.zig");
const metal_def = @import("../metal_def.zig");
const core = @import("core.zig");
const split = @import("../unit_split.zig");
const cooler_call = @import("../cooler_call.zig");

pub const Error = core.Error || error{ MetalKernelCompileFailed, HostArrayRefused };

pub const A = mlx.mlx_array;
pub const S = mlx.mlx_stream;

const Def = metal_def.Def;

/// Row counts at or below this threshold take the 1-row-per-tile decode/verify arm (`TILE_M = 1`),
/// maximizing threadgroup occupancy while keeping adapter weights SLC-resident. Wide prefill (`L > 64`)
/// uses Cooler's NAX `matmul` (or `TILE_M = 4` fallback), preserving exact per-row K-reduction order
/// across all joined batched decode / grouped verify widths (`L = 1..64`).
pub const joined_rows_cap: usize = 64;

pub const Round = enum { trainer, sushi };

pub const SHatMode = enum {
    /// `s_hat = ns * (rms(anchor) / rms(ns))` (re-normalizes `ns` to match `anchor`'s RMS).
    rms_match,
    /// `s_hat = ns * rms(anchor)` (scales normalized state directly by `anchor`'s RMS).
    mul_ref_rms,
};

pub const CdRmsMode = enum {
    /// RMS computed independently per `(row, stream)` over `dim` (`[L, hc, dim]`).
    per_stream,
    /// RMS computed once per `row` over all `hc * dim` elements (`[L, hc * dim]`).
    global,
};

/// Pre-prepared workspace entry weights: `gs`, `gm`, and optional `norm_s_w`/`norm_a_w` MUST be
/// `.float32` (converted once at load; zero per-call `astype`). `a_t` is pre-transposed
/// `[r, 2*D]` or `[hc, r, 2*D]`; `b` is `[r, D]` or `[hc, r, D]`.
pub const EntryBuffers = struct {
    gs: A,
    gm: A,
    a_t: A,
    b: A,
    /// Optional zero-centered RMSNorm weights (`1 + w`), `.float32`, `[dim]` or `[hc, dim]`.
    norm_s_w: ?A = null,
    norm_a_w: ?A = null,
    s_hat_mode: SHatMode = .rms_match,
    /// When true, `gs` already holds pre-baked `tanh(gs)` and `tanh` is skipped.
    gs_is_tanh: bool = false,
    /// When true (`v4` RMS-matched delta), scales `delta = mid @ b` to match `rms(anchor)` per stream.
    delta_rms_match: bool = false,
    eps: f32 = 1e-6,
};

/// Result of `entryNormConcat`: normalized concatenated input `cat: [L, hc, 2*D]` and
/// precomputed per-stream `stats: [L, hc, 3]` (`[rms_s, rms_a, s_scale]` in `.float32`).
pub const EntryNormResult = struct {
    cat: A,
    stats: A,

    pub fn deinit(self: EntryNormResult) void {
        _ = mlx.mlx_array_free(self.cat);
        _ = mlx.mlx_array_free(self.stats);
    }
};

/// Pre-prepared cross-pass residual mixer weights: `one_plus_dk`, `gamma`, and optional `norm_w`
/// MUST be `.float32` (converted once at load). `a_t` is `[r, D]` or `[hc, r, D]`;
/// `b` is `[r, D]` or `[hc, r, D]`.
pub const CrossMixBuffers = struct {
    a_t: A,
    b: A,
    one_plus_dk: A,
    gamma: A,
    /// Optional zero-centered RMSNorm weight (`1 + w`), `.float32`, `[dim]` or `[hc, dim]`.
    norm_w: ?A = null,
    /// When true (`v4` RMS-matched delta), scales `delta = mid @ b` to match `rms(h_cur)` per stream.
    delta_rms_match: bool = false,
    eps: f32 = 1e-6,
};

/// Optional modifiers for direct `crossUpMixWith` / `crossUpMixIntoWith` calls.
pub const CrossUpOpts = struct {
    /// When true (`v4` RMS-matched delta), scales `delta = mid @ b` to match `rms(h_cur)` per stream.
    delta_rms_match: bool = false,
    eps: f32 = 1e-6,
};

/// Pre-prepared low-rank adapter pair: `a_t` is pre-transposed `[r, K]` (2D) or `[G, r, K]`
/// (grouped 3D); `b` is `[r, N]` or `[G, r, N]`. Use `prepareLoraAT` at load time.
pub const LoraPair = struct {
    a_t: A,
    b: A,
    scale: f32 = 1.0,
    round: Round = .sushi,
    /// Optional explicit output dtype override (defaults to `dtype(base)`).
    out_dtype: ?mlx.mlx_dtype = null,
    /// When true, `b` is known all-zero and `loraAdd` returns `base` unchanged.
    zero: bool = false,
};

/// Hyper-connection stream expand buffers (`x: [L, hc, N]`, `post: [L, hc]` f32, `comb: [L, hc, hc]` f32).
pub const HcExpand = struct {
    x: A,
    post: A,
    comb: A,
};

/// Maximum hyper-connection stream count supported by `loraAddExpand`.
pub const expand_max_hc: usize = 8;

/// Maximum hidden width served by the single-dispatch register-cached `loraUpAddRmsNorm` kernel.
pub const rmsnorm_fast_max_n: usize = 8192;

// ── Precompiled Metal kernel sources (registered in src/tensor/metallib_shared.zig) ──

/// Shared `fc_dtype` typed scalar/vec4 load/store/copy/round helpers and 1-barrier 256-thread
/// threadgroup reductions (all dtype branches dead-code-eliminated per PSO via Metal FCs).
pub const LOOP_HEADER = msl.LOOP_HEADER;

/// Kernel 1: Unified single-output fused loop kernel (`OP`: 0 = lora_up_add, 1 = entry_up_mix,
/// 2 = cross_up_mix, 3 = lora_down, 4 = rms_one_plus, 5 = cd_hidden). Specialized per PSO via
/// `OP`, `LAYOUT`, `GROUPED_W`, `TILE_M`, `T`, `WT`, `OT`, `FT` (`fc_int`/`fc_bool`/`fc_dtype`)
/// so every PSO compiles to exact zero-branch machine code while keeping `sushi.metallib` tiny.
pub const LOOP_PROJ_SOURCE = msl.LOOP_PROJ_SOURCE;

/// Kernel 2: Single-pass vectorized `entry_norm_concat` emitting both `cat: [L, hc, 2*D]` and
/// `stats: [L, hc, 3]` (`[rms_s, rms_a, s_scale]`). Register-caches `vec4` loads for `D <= 8192`
/// (1 DRAM read, 1 barrier when `norm_s_w == null`), with 2-pass fallback for `D > 8192`.
pub const ENTRY_NORM_CONCAT_SOURCE = msl.ENTRY_NORM_CONCAT_SOURCE;

/// Kernel 3: Fused gate+up LoRA up-projection + `.trainer`/`.sushi` rounding + clamped SwiGLU
/// in 1 dispatch (`[L, N]`). Supports separate `mid_g`/`mid_u` OR zero-slice stacked `mid` via
/// `(mg_stride, mg_off)` / `(mu_stride, mu_off)` scalars; bit-exact to `2x loraUpAdd + clampedSwiglu`.
pub const LORA_PAIR_SWIGLU_SOURCE = msl.LORA_PAIR_SWIGLU_SOURCE;

/// Header for Kernel 4 (`sushi_loop_lora_up_rmsnorm`): register-cached single-pass LoRA up-add + RMSNorm
/// specialized by `CAP` (`8`/`16`/`32` floats/thread for `N <= 2048`/`4096`/`8192`).
pub const LORA_UP_RMSNORM_HEADER = msl.LORA_UP_RMSNORM_HEADER;

/// Kernel 4: Fused LoRA up-add + RMSNorm (`[L, N]`, `N <= 8192`) in 1 dispatch (256 threads/row).
pub const LORA_UP_RMSNORM_SOURCE = msl.LORA_UP_RMSNORM_SOURCE;

/// Kernel 5: Fused LoRA up-add + hyper-connection stream expand (`[L, HC, N]`, `HC in 1..8`) in
/// 1 dispatch. Computes `y = loraUpAdd(base, mid, b, scale, round, XT)` in registers, then
/// `out[r, i, n] = XT(fma(post[r, i], y, sum_j fma(comb[r, j, i], x[r, j, n], acc)))`.
pub const LORA_UP_EXPAND_SOURCE = msl.LORA_UP_EXPAND_SOURCE;

/// Kernel 6 (`sushi_loop_up_proj_ss`): full-GPU Stage 1 of `v4` `delta_rms_match`.
/// Launches `ceil(D/128) * hc * ceil(L/TILE_M)` threadgroups (128 threads each, coalesced along `D`)
/// to compute `acc_out = mid @ b` (`[L, hc, D]` f32) and per-tile sum-of-squares `part_ss` (`[L, hc, n_tiles]` f32).
pub const UP_PROJ_SS_SOURCE = msl.UP_PROJ_SS_SOURCE;

/// Kernel 7 (`sushi_loop_up_mix_rms`): 0-weight-read Stage 2 of `v4` `delta_rms_match` for arbitrary `D`
/// (`MODE == 0` entry, `MODE == 1` cross-mix with in-place support; vectorized `float4` fast path).
pub const UP_MIX_RMS_SOURCE = msl.UP_MIX_RMS_SOURCE;

/// Kernel 8 (`sushi_loop_lora_up_rope`): Fused 2D LoRA up-add + adjacent-pair tail-RoPE (`[L, H * head_dim]`)
/// in 1 dispatch (128 threads/TG, `simd_shuffle_xor(yv, 1u)` partner exchange in registers; zero extra TG memory,
/// in-place safe over `base`). Bit-exact to `loraUpAdd(..., out_dtype)` followed by `ropeTailInPlace`.
pub const LORA_UP_ROPE_SOURCE = msl.LORA_UP_ROPE_SOURCE;

/// Kernel 9 (`sushi_loop_lora_down_splitk`): 1-dispatch counted split-K LoRA down-projection for
/// decode, narrow verify, and joined batch (`L <= joined_rows_cap`, `K >= 1024`, `(K & 3) == 0`,
/// Cooler stream). Tiles up to 4 rows per TG (`m_act = min(4, L - r0)`) and counts per `(m_blk, g)`
/// (`blk = uint(gm)`, `arrivals = uint(r_blks * s_k)`), so `n_counters = G * m_blks <= 128 <= 256`
/// unconditionally for every `R` and `L <= 32`. Split factor `S` depends strictly on `(K, G)` —
/// never `R` — keeping both stacked vs unstacked AND joined `L = 1..32` vs solo `L = 1` 0-ULP bit-exact.
pub const LORA_DOWN_SPLITK_SOURCE = msl.LORA_DOWN_SPLITK_SOURCE;

/// Kernel 10 (`sushi_loop_lora_up_rmsnorm_mt`): 1-dispatch multi-TG counted LoRA up-add + RMSNorm
/// for Cooler stream (`L <= joined_rows_cap`, `512 <= N <= 8192`). Launches `ntg = (N + 127) / 128`
/// threadgroups of 128 threads per row so all GPU cores read `b` in parallel with zero register spill;
/// writes device-coherent `yv` to `out` and partial sum-of-squares to `ctr[CTR_OFF..]`; the last TG
/// sums partials in fixed order `0..ntg-1`, normalizes `out` from L2, and self-resets `ctr[r] = 0u`.
pub const LORA_UP_RMSNORM_MT_SOURCE = msl.LORA_UP_RMSNORM_MT_SOURCE;

// ── Kernel definitions ──

var loop_proj_def: Def = .{
    .name = "sushi_loop_proj",
    .ins = &.{ "base", "aux", "mid", "b", "p0", "p1", "p2", "stats", "scale", "flags", "eps_s" },
    .outs = &.{"out"},
    .source = LOOP_PROJ_SOURCE,
    .header = LOOP_HEADER,
};

var entry_norm_concat_def: Def = .{
    .name = "sushi_loop_entry_norm_concat",
    .ins = &.{ "anchor", "prev", "norm_s_w", "norm_a_w", "eps", "modes" },
    .outs = &.{ "cat", "stats" },
    .source = ENTRY_NORM_CONCAT_SOURCE,
    .header = LOOP_HEADER,
};

var lora_pair_swiglu_def: Def = .{
    .name = "sushi_loop_lora_pair_swiglu",
    .ins = &.{ "base_g", "base_u", "mid_g", "mid_u", "b_g", "b_u", "scale_g", "scale_u", "limit", "flags", "mg_stride", "mg_off", "mu_stride", "mu_off" },
    .outs = &.{"out"},
    .source = LORA_PAIR_SWIGLU_SOURCE,
    .header = LOOP_HEADER,
};

var lora_up_rmsnorm_def: Def = .{
    .name = "sushi_loop_lora_up_rmsnorm",
    .ins = &.{ "base", "mid", "b", "norm_w", "scale", "flags", "eps" },
    .outs = &.{"out"},
    .source = LORA_UP_RMSNORM_SOURCE,
    .header = LORA_UP_RMSNORM_HEADER,
};

var lora_up_expand_def: Def = .{
    .name = "sushi_loop_lora_up_expand",
    .ins = &.{ "base", "mid", "b", "x", "post", "comb", "scale", "flags" },
    .outs = &.{"out"},
    .source = LORA_UP_EXPAND_SOURCE,
    .header = LOOP_HEADER,
};

var up_proj_ss_def: Def = .{
    .name = "sushi_loop_up_proj_ss",
    .ins = &.{ "mid", "b", "hc_s" },
    .outs = &.{ "acc_out", "part_ss" },
    .source = UP_PROJ_SS_SOURCE,
    .header = LOOP_HEADER,
};

var up_mix_rms_def: Def = .{
    .name = "sushi_loop_up_mix_rms",
    .ins = &.{ "base", "aux", "acc", "part_ss", "p0", "p1", "p2", "stats", "flags", "eps" },
    .outs = &.{"out"},
    .source = UP_MIX_RMS_SOURCE,
    .header = LOOP_HEADER,
};

var lora_up_rope_def: Def = .{
    .name = "sushi_loop_lora_up_rope",
    .ins = &.{ "base", "mid", "b", "freqs", "pos", "scale", "flags", "head_dim", "rope_dim" },
    .outs = &.{"out"},
    .source = LORA_UP_ROPE_SOURCE,
    .header = LOOP_HEADER,
};

var lora_down_splitk_def: Def = .{
    .name = "sushi_loop_lora_down_splitk",
    .ins = &.{ "x", "a_t", "s_k_arg", "chunk_k_arg" },
    .outs = &.{ "out", "part", "ctr" },
    .source = LORA_DOWN_SPLITK_SOURCE,
    .header = LOOP_HEADER,
};

var lora_up_rmsnorm_mt_def: Def = .{
    .name = "sushi_loop_lora_up_rmsnorm_mt",
    .ins = &.{ "base", "mid", "b", "norm_w", "scale", "flags", "eps" },
    .outs = &.{ "out", "ctr" },
    .source = LORA_UP_RMSNORM_MT_SOURCE,
    .header = LOOP_HEADER,
};

// ── Low-level checked MLX/Cooler helpers ──

fn ci(v: usize) c_int {
    return @intCast(v);
}

fn isFloatDtype(dt: mlx.mlx_dtype) bool {
    return dt == .bfloat16 or dt == .float16 or dt == .float32;
}

fn opShare(x: A) !A {
    var o = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_array_set(&o, x));
    return o;
}

fn opAstype(s: S, x: A, dt: mlx.mlx_dtype) !A {
    if (mlx.mlx_array_dtype(x) == dt) return opShare(x);
    var o = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_astype(&o, x, dt, s));
    return o;
}

fn opReshape(s: S, x: A, shape: []const c_int) !A {
    var o = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_reshape(&o, x, shape.ptr, shape.len, s));
    return o;
}

fn opTranspose(s: S, x: A, axes: []const c_int) !A {
    var o = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_transpose_axes(&o, x, axes.ptr, axes.len, s));
    return o;
}

fn opContiguous(s: S, x: A) !A {
    var o = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_contiguous(&o, x, false, s));
    return o;
}

fn opMatmul(s: S, a: A, b: A) !A {
    var o = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_matmul(&o, a, b, s));
    return o;
}

fn opRmsNorm(s: S, x: A, w: A, eps: f32) !A {
    var o = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_fast_rms_norm(&o, x, w, eps, s));
    return o;
}

fn opZeros(s: S, shape: []const c_int, dt: mlx.mlx_dtype) !A {
    var o = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(o);
    try mlx.check(mlx.mlx_zeros(&o, shape.ptr, shape.len, dt, s));
    return o;
}

fn transposeRowMajor(s: S, base: A, l: usize, gn: usize, out_dt: mlx.mlx_dtype) !A {
    if (l == 1) {
        const r = try opReshape(s, base, &.{ 1, ci(gn) });
        if (mlx.mlx_array_dtype(r) == out_dt) return r;
        defer _ = mlx.mlx_array_free(r);
        return opAstype(s, r, out_dt);
    }
    const tr = try opTranspose(s, base, &.{ 1, 0, 2 });
    defer _ = mlx.mlx_array_free(tr);
    const r = try opReshape(s, tr, &.{ ci(l), ci(gn) });
    if (mlx.mlx_array_dtype(r) == out_dt) return r;
    defer _ = mlx.mlx_array_free(r);
    return opAstype(s, r, out_dt);
}

fn makeScalarF32(s: S, v: f32) !A {
    const host = mlx.engine.enter(s);
    defer host.end();
    return mlx.newFloat(v);
}

fn makeScalarI32(s: S, v: i32) !A {
    const host = mlx.engine.enter(s);
    defer host.end();
    return mlx.newInt(v);
}

fn canWriteInto(s: S, dst: A, out_dt: mlx.mlx_dtype) bool {
    if (out_dt != mlx.mlx_array_dtype(dst)) return false;
    if (!mlx.engine.isStream(s) or !mlx.engine.isOurs(dst)) return false;
    const t = core.of(dst);
    return !t.repeats() and t.rowContiguous() and t.pending == null and (core.sole(t.store) catch false);
}

fn canWriteDest(s: S, dst: A, min_elems: usize, out_dt: mlx.mlx_dtype) bool {
    if (dst.ctx == null) return false;
    if (mlx.mlx_array_size(dst) < min_elems) return false;
    return canWriteInto(s, dst, out_dt);
}

fn sharesStore(a: A, b: A) bool {
    if (a.ctx == null or b.ctx == null) return false;
    if (!mlx.engine.isOurs(a) or !mlx.engine.isOurs(b)) return false;
    return mlx.engine.storeKey(a) == mlx.engine.storeKey(b);
}

const Shape3 = struct { l: usize, hc: usize, d: usize, was_2d: bool };

fn parseStreamShape(x: A) !Shape3 {
    const sh = mlx.getShape(x);
    if (sh.len == 3) {
        if (sh[0] <= 0 or sh[1] <= 0 or sh[2] <= 0) return error.TensorShape;
        return .{ .l = @intCast(sh[0]), .hc = @intCast(sh[1]), .d = @intCast(sh[2]), .was_2d = false };
    }
    if (sh.len == 2) {
        if (sh[0] <= 0 or sh[1] <= 0) return error.TensorShape;
        return .{ .l = @intCast(sh[0]), .hc = 1, .d = @intCast(sh[1]), .was_2d = true };
    }
    return error.TensorShape;
}

fn sameShape(a: A, b: A) bool {
    return std.mem.eql(c_int, mlx.getShape(a), mlx.getShape(b));
}

fn requireF32(x: A) !void {
    if (mlx.mlx_array_dtype(x) != .float32) return core.refusing("loop_ops expects a float32 parameter tensor", error.TensorDtype);
}

/// Validates optional `.float32` RMSNorm weight shape (`[D]`/`[1, D]` -> 1; `[hc, D]` -> 2).
fn normWeightMode(w_opt: ?A, hc: usize, d: usize) !u32 {
    const w = w_opt orelse return 0;
    try requireF32(w);
    const sh = mlx.getShape(w);
    if (sh.len == 1 and sh[0] == ci(d)) return 1;
    if (sh.len == 2 and sh[1] == ci(d)) {
        if (sh[0] == 1) return 1;
        if (sh[0] == ci(hc)) return 2;
    }
    return error.TensorShape;
}

/// Validates `.float32` gate weight (`gs`/`gm`) shape (`[D]`/`[1, D]` -> false; `[hc, D]` -> true).
fn gatePerHc(w: A, hc: usize, d: usize) !bool {
    try requireF32(w);
    const sh = mlx.getShape(w);
    if (sh.len == 1 and sh[0] == ci(d)) return false;
    if (sh.len == 2 and sh[1] == ci(d)) {
        if (sh[0] == ci(hc)) return hc > 1;
        if (sh[0] == 1) return false;
    }
    return error.TensorShape;
}

/// Validates `.float32` cross-mix coeff shape: 0 = `[1]`/`[1,1]`, 1 = `[D]`/`[1,D]`, 2 = `[hc,D]`, 3 = `[hc]`/`[hc,1]`.
fn crossCoeffMode(w: A, hc: usize, d: usize) !u32 {
    try requireF32(w);
    const sh = mlx.getShape(w);
    if (sh.len == 1) {
        if (sh[0] == 1) return 0;
        if (sh[0] == ci(d)) return 1;
        if (sh[0] == ci(hc)) return 3;
        return error.TensorShape;
    }
    if (sh.len == 2) {
        if (sh[0] == 1 and sh[1] == 1) return 0;
        if (sh[0] == 1 and sh[1] == ci(d)) return 1;
        if (sh[0] == ci(hc) and sh[1] == ci(d)) return 2;
        if (sh[0] == ci(hc) and sh[1] == 1) return 3;
        return error.TensorShape;
    }
    return error.TensorShape;
}

fn asStream3(s: S, x: A, info: Shape3) !A {
    if (!info.was_2d) return opShare(x);
    return opReshape(s, x, &.{ ci(info.l), 1, ci(info.d) });
}

// ── Public load-time helper ──

/// Pre-transposes a LoRA / entry / cross `A` weight from `[K, r]` -> contiguous `[r, K]` (2D)
/// or `[G, K, r]` -> contiguous `[G, r, K]` (3D) once at load time so hot paths never transpose.
pub fn prepareLoraAT(s: S, a: A) Error!A {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("loop_prepareLoraAT", @TypeOf(prepareLoraAT), .{ s, a });
    const sh = mlx.getShape(a);
    if (sh.len == 2) {
        const t = try opTranspose(s, a, &.{ 1, 0 });
        defer _ = mlx.mlx_array_free(t);
        return opContiguous(s, t);
    }
    if (sh.len == 3) {
        const t = try opTranspose(s, a, &.{ 0, 2, 1 });
        defer _ = mlx.mlx_array_free(t);
        return opContiguous(s, t);
    }
    return error.TensorShape;
}

// ── Public LoRA fused primitives ──

fn loraDownDispatch(s: S, x: A, a_t: A, layout: c_int, grouped_a: bool, l: usize, g: usize, k: usize, r: usize) !A {
    const dt = mlx.mlx_array_dtype(x);
    const wdt = mlx.mlx_array_dtype(a_t);
    if (!isFloatDtype(dt) or !isFloatDtype(wdt)) return core.refusing("loraDown requires float16/bfloat16/float32 operands", error.TensorDtype);

    // Wide prefill fast path: when WT == T and layout is standard 2D or grouped 3D, use Cooler's
    // native matmul with zero-copy transpose view on a_t (0 astype on x; tiny [L, r] cast only).
    if (l > joined_rows_cap and wdt == dt and (layout == 0 or layout == 2)) {
        const a_view = if (layout == 0)
            try opTranspose(s, a_t, &.{ 1, 0 })
        else
            try opTranspose(s, a_t, &.{ 0, 2, 1 });
        defer _ = mlx.mlx_array_free(a_view);
        const mm = try opMatmul(s, x, a_view);
        if (dt == .float32) return mm;
        defer _ = mlx.mlx_array_free(mm);
        return opAstype(s, mm, .float32);
    }

    const out_shape_2 = [_]c_int{ ci(l), ci(r) };
    const out_shape_s = [_]c_int{ ci(l), ci(g), ci(r) };
    const out_shape_g = [_]c_int{ ci(g), ci(l), ci(r) };
    const out_shape: []const c_int = switch (layout) {
        0 => &out_shape_2,
        1 => &out_shape_s,
        else => &out_shape_g,
    };

    // 1-dispatch counted split-K for decode, narrow verify, and joined batch (`L <= joined_rows_cap`,
    // `K >= 1024`, `(K & 3) == 0`). Tiles 4 rows/TG (`m_blks = (L + 3) / 4`) and counts per `(m_blk, g)`
    // (`n_counters = g * m_blks <= 128 <= 256` unconditionally when `s_k >= 2`, since `g <= 16` and
    // `m_blks <= 8`). Neither admission nor `s_k` depends on `R`, keeping both stacked vs unstacked
    // AND joined `L = 1..32` vs solo `L = 1` 0-ULP bit-exact across every `R`.
    if (mlx.engine.isEnabled() and core.isStream(s) and core.isOurs(x) and core.isOurs(a_t) and l <= joined_rows_cap and k >= 1024 and (k & 3) == 0) {
        const max_s: usize = @min(@as(usize, 16), @divTrunc(@as(usize, 32), @max(@as(usize, 1), g)));
        const s_k: usize = @min(max_s, @divTrunc(k, 256));
        const r_blks: usize = (r + 3) / 4;
        const m_blks: usize = (l + 3) / 4;
        const n_counters: usize = g * m_blks;
        if (s_k >= 2 and n_counters <= core.counter_words) {
            const chunk_k: usize = (((k + s_k - 1) / s_k) + 3) & ~@as(usize, 3);
            const s_k_t = try makeScalarI32(s, @intCast(s_k));
            defer _ = mlx.mlx_array_free(s_k_t);
            const chunk_k_t = try makeScalarI32(s, @intCast(chunk_k));
            defer _ = mlx.mlx_array_free(chunk_k_t);
            const part_shape = [_]c_int{ ci(l * g * s_k), ci(r) };
            const ctr_shape = [_]c_int{core.counter_page_words};
            const scope = mlx.engine.enter(s);
            defer scope.end();
            var outs: [3]A = undefined;
            try metal_def.launchCounted(
                s,
                &lora_down_splitk_def,
                &.{ x, a_t, s_k_t, chunk_k_t },
                &.{
                    .{ .shape = out_shape, .dt = .float32 },
                    .{ .shape = &part_shape, .dt = .float32 },
                    .{ .shape = &ctr_shape, .dt = .uint32 },
                },
                .{ 128 * r_blks, g * m_blks, s_k },
                .{ 128, 1, 1 },
                &.{
                    .{ .name = "LAYOUT", .v = layout },
                    .{ .name = "GROUPED_W", .v = @intFromBool(grouped_a) },
                },
                &.{ .{ .name = "T", .dt = dt }, .{ .name = "WT", .dt = wdt } },
                &outs,
            );
            _ = mlx.mlx_array_free(outs[1]);
            _ = mlx.mlx_array_free(outs[2]);
            return outs[0];
        }
    }

    const tile_m: usize = if (l > joined_rows_cap) 4 else 1;

    const zero_f = try makeScalarF32(s, 0.0);
    defer _ = mlx.mlx_array_free(zero_f);
    const zero_i = try makeScalarI32(s, 0);
    defer _ = mlx.mlx_array_free(zero_i);

    var outs: [1]A = undefined;
    try metal_def.launch(
        s,
        &loop_proj_def,
        &.{ x, x, x, a_t, x, x, x, x, zero_f, zero_i, zero_f },
        &.{.{ .shape = out_shape, .dt = .float32 }},
        .{ 128 * ((r + 3) / 4), g, (l + tile_m - 1) / tile_m },
        .{ 128, 1, 1 },
        &.{
            .{ .name = "OP", .v = 3 },
            .{ .name = "LAYOUT", .v = layout },
            .{ .name = "GROUPED_W", .v = @intFromBool(grouped_a) },
            .{ .name = "TILE_M", .v = ci(tile_m) },
        },
        &.{ .{ .name = "T", .dt = dt }, .{ .name = "WT", .dt = wdt }, .{ .name = "OT", .dt = .float32 }, .{ .name = "FT", .dt = dt } },
        &outs,
    );
    return outs[0];
}

/// Fused LoRA down-projection (`x @ a_t^T` -> `f32` `mid`):
/// - 2D `x: [L, K]`, `a_t: [r, K]` -> `[L, r]`
/// - Stream `x: [L, hc, K]`, `a_t: [r, K]` -> `[L, hc, r]`
/// - Grouped 3D `x: [G, L, K]`, `a_t: [G, r, K]` -> `[G, L, r]`
pub fn loraDown(s: S, x: A, a_t: A) Error!A {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("loop_loraDown", @TypeOf(loraDown), .{ s, x, a_t });
    const xsh = mlx.getShape(x);
    const ash = mlx.getShape(a_t);
    if (xsh.len == 2 and ash.len == 2) {
        if (xsh[0] <= 0 or xsh[1] <= 0 or ash[0] <= 0 or ash[1] != xsh[1]) return error.TensorShape;
        return loraDownDispatch(s, x, a_t, 0, false, @intCast(xsh[0]), 1, @intCast(xsh[1]), @intCast(ash[0]));
    }
    if (xsh.len == 3 and ash.len == 2) {
        if (xsh[0] <= 0 or xsh[1] <= 0 or xsh[2] <= 0 or ash[0] <= 0 or ash[1] != xsh[2]) return error.TensorShape;
        return loraDownDispatch(s, x, a_t, 1, false, @intCast(xsh[0]), @intCast(xsh[1]), @intCast(xsh[2]), @intCast(ash[0]));
    }
    if (xsh.len == 3 and ash.len == 3) {
        if (xsh[0] <= 0 or xsh[1] <= 0 or xsh[2] <= 0 or ash[0] != xsh[0] or ash[1] <= 0 or ash[2] != xsh[2]) return error.TensorShape;
        return loraDownDispatch(s, x, a_t, 2, true, @intCast(xsh[1]), @intCast(xsh[0]), @intCast(xsh[2]), @intCast(ash[1]));
    }
    return error.TensorShape;
}

/// Fused stream-layout down-projection for `[L, hc, K]` with shared `[r, K]` OR per-stream `[hc, r, K]`
/// `a_t` -> `[L, hc, r]` (`.float32`), using native stream strides with zero transposes.
pub fn loraDownStream(s: S, x: A, a_t: A) Error!A {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("loop_loraDownStream", @TypeOf(loraDownStream), .{ s, x, a_t });
    const xsh = mlx.getShape(x);
    const ash = mlx.getShape(a_t);
    if (xsh.len != 3 or xsh[0] <= 0 or xsh[1] <= 0 or xsh[2] <= 0) return error.TensorShape;
    if (ash.len == 2) {
        if (ash[0] <= 0 or ash[1] != xsh[2]) return error.TensorShape;
        return loraDownDispatch(s, x, a_t, 1, false, @intCast(xsh[0]), @intCast(xsh[1]), @intCast(xsh[2]), @intCast(ash[0]));
    }
    if (ash.len == 3) {
        if (ash[0] != xsh[1] or ash[1] <= 0 or ash[2] != xsh[2]) return error.TensorShape;
        return loraDownDispatch(s, x, a_t, 1, true, @intCast(xsh[0]), @intCast(xsh[1]), @intCast(xsh[2]), @intCast(ash[1]));
    }
    return error.TensorShape;
}

pub fn loraUpAddImpl(s: S, base: A, mid: A, b: A, scale: f32, round: Round, out_dtype: ?mlx.mlx_dtype, in_place: bool) Error!A {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("loop_loraUpAddImpl", @TypeOf(loraUpAddImpl), .{ s, base, mid, b, scale, round, out_dtype, in_place });
    const dt = mlx.mlx_array_dtype(base);
    const wdt = mlx.mlx_array_dtype(b);
    const out_dt = out_dtype orelse dt;
    if (!isFloatDtype(dt) or !isFloatDtype(wdt) or !isFloatDtype(out_dt)) return core.refusing("loraUpAdd requires float16/bfloat16/float32 operands", error.TensorDtype);
    try requireF32(mid);

    const bsh = mlx.getShape(base);
    const msh = mlx.getShape(mid);
    const wsh = mlx.getShape(b);
    if (bsh.len != msh.len or bsh.len < 2 or bsh.len > 3) return error.TensorShape;
    for (0..bsh.len - 1) |i| {
        if (bsh[i] != msh[i] or bsh[i] <= 0) return error.TensorShape;
    }
    if (bsh[bsh.len - 1] <= 0 or msh[msh.len - 1] <= 0) return error.TensorShape;

    var layout: c_int = 0;
    var grouped_b = false;
    var l: usize = 0;
    var g: usize = 1;
    var n: usize = 0;
    if (bsh.len == 2 and wsh.len == 2) {
        if (wsh[0] != msh[1] or wsh[1] != bsh[1]) return error.TensorShape;
        layout = 0;
        l = @intCast(bsh[0]);
        n = @intCast(bsh[1]);
    } else if (bsh.len == 3 and wsh.len == 2) {
        if (wsh[0] != msh[2] or wsh[1] != bsh[2]) return error.TensorShape;
        layout = 1;
        l = @intCast(bsh[0]);
        g = @intCast(bsh[1]);
        n = @intCast(bsh[2]);
    } else if (bsh.len == 3 and wsh.len == 3) {
        if (wsh[0] != bsh[0] or wsh[1] != msh[2] or wsh[2] != bsh[2]) return error.TensorShape;
        layout = 2;
        grouped_b = true;
        g = @intCast(bsh[0]);
        l = @intCast(bsh[1]);
        n = @intCast(bsh[2]);
    } else return error.TensorShape;

    if (scale == 0.0) return opAstype(s, base, out_dt);

    const sc_t = try makeScalarF32(s, scale);
    defer _ = mlx.mlx_array_free(sc_t);
    const fl_t = try makeScalarI32(s, if (round == .sushi) 1 else 0);
    defer _ = mlx.mlx_array_free(fl_t);

    const into: ?A = if (in_place and canWriteInto(s, base, out_dt)) base else null;
    var outs: [1]A = undefined;
    try metal_def.launch(
        s,
        &loop_proj_def,
        &.{ base, base, mid, b, mid, mid, mid, mid, sc_t, fl_t, sc_t },
        &.{.{ .shape = bsh, .dt = out_dt, .into = into }},
        .{ 128 * ((n + 127) / 128), g, (l + 3) / 4 },
        .{ 128, 1, 1 },
        &.{
            .{ .name = "OP", .v = 0 },
            .{ .name = "LAYOUT", .v = layout },
            .{ .name = "GROUPED_W", .v = @intFromBool(grouped_b) },
            .{ .name = "TILE_M", .v = 4 },
        },
        &.{ .{ .name = "T", .dt = dt }, .{ .name = "WT", .dt = wdt }, .{ .name = "OT", .dt = out_dt }, .{ .name = "FT", .dt = .float32 } },
        &outs,
    );
    return outs[0];
}

/// Fused up-projection + scale + `.trainer`/`.sushi` rounding + add to `base` (non-aliasing fresh output).
pub fn loraUpAdd(s: S, base: A, mid: A, b: A, scale: f32, round: Round, out_dtype: ?mlx.mlx_dtype) !A {
    return loraUpAddImpl(s, base, mid, b, scale, round, out_dtype, false);
}

/// Fused up-projection + add writing directly over `base` via `OutSpec{ .into = base }` (0-B output
/// allocation when `out_dt == dtype(base)` and `base` is a row-contiguous Cooler tensor).
pub fn loraUpAddInto(s: S, base: A, mid: A, b: A, scale: f32, round: Round, out_dtype: ?mlx.mlx_dtype) !A {
    return loraUpAddImpl(s, base, mid, b, scale, round, out_dtype, true);
}

pub fn loraAddImpl(s: S, base: A, x: A, pair: LoraPair, in_place: bool) Error!A {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("loop_loraAddImpl", @TypeOf(loraAddImpl), .{ s, base, x, pair, in_place });
    const out_dt = pair.out_dtype orelse mlx.mlx_array_dtype(base);
    if (!isFloatDtype(out_dt) or !isFloatDtype(mlx.mlx_array_dtype(base)) or !isFloatDtype(mlx.mlx_array_dtype(x))) {
        return core.refusing("loraAdd requires float16/bfloat16/float32 activation operands", error.TensorDtype);
    }
    if (!isFloatDtype(mlx.mlx_array_dtype(pair.a_t)) or mlx.mlx_array_dtype(pair.a_t) != mlx.mlx_array_dtype(pair.b)) {
        return core.refusing("loraAdd requires matching float16/bfloat16/float32 adapter weights", error.TensorDtype);
    }
    const xsh = mlx.getShape(x);
    const bsh = mlx.getShape(base);
    const ash = mlx.getShape(pair.a_t);
    const pbsh = mlx.getShape(pair.b);
    if (xsh.len != bsh.len or xsh.len < 2 or xsh.len > 3) return error.TensorShape;
    for (0..xsh.len - 1) |i| {
        if (xsh[i] != bsh[i] or xsh[i] <= 0) return error.TensorShape;
    }
    if (xsh[xsh.len - 1] <= 0 or bsh[bsh.len - 1] <= 0) return error.TensorShape;
    if (ash.len == 2 and pbsh.len == 2) {
        if (ash[0] <= 0 or ash[1] != xsh[xsh.len - 1] or pbsh[0] != ash[0] or pbsh[1] != bsh[bsh.len - 1]) return error.TensorShape;
    } else if (ash.len == 3 and pbsh.len == 3) {
        if (xsh.len != 3 or ash[0] != xsh[0] or pbsh[0] != xsh[0] or ash[1] <= 0 or ash[2] != xsh[2] or pbsh[1] != ash[1] or pbsh[2] != bsh[2]) {
            return error.TensorShape;
        }
    } else return error.TensorShape;

    if (pair.zero or pair.scale == 0.0) return opAstype(s, base, out_dt);

    const mid = try loraDown(s, x, pair.a_t);
    defer _ = mlx.mlx_array_free(mid);
    return loraUpAddImpl(s, base, mid, pair.b, pair.scale, pair.round, out_dt, in_place);
}

/// Fused 2-dispatch LoRA addition (`loraDown` + `loraUpAdd`), non-aliasing fresh output.
pub fn loraAdd(s: S, base: A, x: A, pair: LoraPair) !A {
    return loraAddImpl(s, base, x, pair, false);
}

/// Fused 2-dispatch LoRA addition writing in place over `base` when eligible (0-B output allocation).
pub fn loraAddInto(s: S, base: A, x: A, pair: LoraPair) !A {
    return loraAddImpl(s, base, x, pair, true);
}

/// Fused grouped LoRA up-add (`[G, L, N]` base + `[G, L, R]` mid @ `[G, R, N]` b) emitting
/// row-major `[L, G * N]` directly in 1 dispatch (eliminating `[G, L, N] -> [L, G, N] -> [L, G*N]` copy).
pub fn loraUpAddRowMajor(s: S, base: A, mid: A, b: A, scale: f32, round: Round, out_dtype: ?mlx.mlx_dtype) Error!A {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("loop_loraUpAddRowMajor", @TypeOf(loraUpAddRowMajor), .{ s, base, mid, b, scale, round, out_dtype });
    const dt = mlx.mlx_array_dtype(base);
    const wdt = mlx.mlx_array_dtype(b);
    const out_dt = out_dtype orelse dt;
    if (!isFloatDtype(dt) or !isFloatDtype(wdt) or !isFloatDtype(out_dt)) return core.refusing("loraUpAddRowMajor requires float16/bfloat16/float32 operands", error.TensorDtype);
    try requireF32(mid);

    const bsh = mlx.getShape(base);
    const msh = mlx.getShape(mid);
    const wsh = mlx.getShape(b);
    if (bsh.len != 3 or msh.len != 3 or wsh.len != 3) return error.TensorShape;
    if (bsh[0] <= 0 or bsh[1] <= 0 or bsh[2] <= 0 or msh[2] <= 0) return error.TensorShape;
    if (msh[0] != bsh[0] or msh[1] != bsh[1] or wsh[0] != bsh[0] or wsh[1] != msh[2] or wsh[2] != bsh[2]) return error.TensorShape;

    const g: usize = @intCast(bsh[0]);
    const l: usize = @intCast(bsh[1]);
    const n: usize = @intCast(bsh[2]);
    if (scale == 0.0) return transposeRowMajor(s, base, l, g * n, out_dt);

    const sc_t = try makeScalarF32(s, scale);
    defer _ = mlx.mlx_array_free(sc_t);
    const fl_t = try makeScalarI32(s, (if (round == .sushi) @as(i32, 1) else 0) | 2);
    defer _ = mlx.mlx_array_free(fl_t);

    const out_shape = [_]c_int{ ci(l), ci(g * n) };
    var outs: [1]A = undefined;
    try metal_def.launch(
        s,
        &loop_proj_def,
        &.{ base, base, mid, b, mid, mid, mid, mid, sc_t, fl_t, sc_t },
        &.{.{ .shape = &out_shape, .dt = out_dt }},
        .{ 128 * ((n + 127) / 128), g, (l + 3) / 4 },
        .{ 128, 1, 1 },
        &.{
            .{ .name = "OP", .v = 0 },
            .{ .name = "LAYOUT", .v = 2 },
            .{ .name = "GROUPED_W", .v = 1 },
            .{ .name = "TILE_M", .v = 4 },
        },
        &.{ .{ .name = "T", .dt = dt }, .{ .name = "WT", .dt = wdt }, .{ .name = "OT", .dt = out_dt }, .{ .name = "FT", .dt = .float32 } },
        &outs,
    );
    return outs[0];
}

/// Fused 2-dispatch grouped LoRA (`loraDown` + `loraUpAddRowMajor`) emitting `[L, G * N]` directly.
pub fn loraAddRowMajor(s: S, base: A, x: A, pair: LoraPair) Error!A {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("loop_loraAddRowMajor", @TypeOf(loraAddRowMajor), .{ s, base, x, pair });
    const out_dt = pair.out_dtype orelse mlx.mlx_array_dtype(base);
    if (!isFloatDtype(out_dt) or !isFloatDtype(mlx.mlx_array_dtype(base)) or !isFloatDtype(mlx.mlx_array_dtype(x))) {
        return core.refusing("loraAddRowMajor requires float16/bfloat16/float32 activation operands", error.TensorDtype);
    }
    if (!isFloatDtype(mlx.mlx_array_dtype(pair.a_t)) or mlx.mlx_array_dtype(pair.a_t) != mlx.mlx_array_dtype(pair.b)) {
        return core.refusing("loraAddRowMajor requires matching float16/bfloat16/float32 adapter weights", error.TensorDtype);
    }
    const xsh = mlx.getShape(x);
    const bsh = mlx.getShape(base);
    const ash = mlx.getShape(pair.a_t);
    const pbsh = mlx.getShape(pair.b);
    if (xsh.len != 3 or bsh.len != 3 or ash.len != 3 or pbsh.len != 3) return error.TensorShape;
    if (xsh[0] <= 0 or xsh[1] <= 0 or xsh[2] <= 0 or bsh[2] <= 0 or ash[1] <= 0) return error.TensorShape;
    if (bsh[0] != xsh[0] or bsh[1] != xsh[1] or ash[0] != xsh[0] or pbsh[0] != xsh[0] or ash[2] != xsh[2] or pbsh[1] != ash[1] or pbsh[2] != bsh[2]) {
        return error.TensorShape;
    }

    const g: usize = @intCast(bsh[0]);
    const l: usize = @intCast(bsh[1]);
    const n: usize = @intCast(bsh[2]);
    if (pair.zero or pair.scale == 0.0) return transposeRowMajor(s, base, l, g * n, out_dt);

    const mid = try loraDown(s, x, pair.a_t);
    defer _ = mlx.mlx_array_free(mid);
    return loraUpAddRowMajor(s, base, mid, pair.b, pair.scale, pair.round, out_dt);
}

fn loraUpPairSwigluImpl(
    s: S,
    base_g: A,
    base_u: A,
    mid_g: A,
    mid_u: A,
    mg_stride: usize,
    mg_off: usize,
    mu_stride: usize,
    mu_off: usize,
    b_g: A,
    b_u: A,
    scale_g: f32,
    scale_u: f32,
    round_g: Round,
    round_u: Round,
    swiglu_limit: f32,
    out_dtype: mlx.mlx_dtype,
) !A {
    const tg = mlx.mlx_array_dtype(base_g);
    const tu = mlx.mlx_array_dtype(base_u);
    const wg = mlx.mlx_array_dtype(b_g);
    const wu = mlx.mlx_array_dtype(b_u);
    if (!isFloatDtype(tg) or !isFloatDtype(tu) or !isFloatDtype(wg) or !isFloatDtype(wu) or !isFloatDtype(out_dtype)) {
        return core.refusing("loraUpPairSwiglu requires float16/bfloat16/float32 operands", error.TensorDtype);
    }
    try requireF32(mid_g);
    try requireF32(mid_u);

    const gsh = mlx.getShape(base_g);
    const ush = mlx.getShape(base_u);
    const bgsh = mlx.getShape(b_g);
    const bush = mlx.getShape(b_u);
    const mgsh = mlx.getShape(mid_g);
    const mush = mlx.getShape(mid_u);
    if (gsh.len != 2 or ush.len != 2 or bgsh.len != 2 or bush.len != 2 or mgsh.len != 2 or mush.len != 2) return error.TensorShape;
    if (gsh[0] <= 0 or gsh[1] <= 0 or bgsh[0] <= 0 or bush[0] <= 0) return error.TensorShape;
    if (ush[0] != gsh[0] or ush[1] != gsh[1] or bgsh[1] != gsh[1] or bush[1] != gsh[1]) return error.TensorShape;
    if (mgsh[0] != gsh[0] or mush[0] != gsh[0]) return error.TensorShape;
    const rg: usize = @intCast(bgsh[0]);
    const ru: usize = @intCast(bush[0]);
    if (mgsh[1] != ci(mg_stride) or mush[1] != ci(mu_stride)) return error.TensorShape;
    if (mg_off + rg > mg_stride or mu_off + ru > mu_stride) return error.TensorShape;

    const l: usize = @intCast(gsh[0]);
    const n: usize = @intCast(gsh[1]);
    const sg_t = try makeScalarF32(s, scale_g);
    defer _ = mlx.mlx_array_free(sg_t);
    const su_t = try makeScalarF32(s, scale_u);
    defer _ = mlx.mlx_array_free(su_t);
    const lim_t = try makeScalarF32(s, swiglu_limit);
    defer _ = mlx.mlx_array_free(lim_t);
    const flags: i32 = (if (round_g == .sushi) @as(i32, 1) else 0) | (if (round_u == .sushi) @as(i32, 2) else 0);
    const fl_t = try makeScalarI32(s, flags);
    defer _ = mlx.mlx_array_free(fl_t);
    const mgs_t = try makeScalarI32(s, ci(mg_stride));
    defer _ = mlx.mlx_array_free(mgs_t);
    const mgo_t = try makeScalarI32(s, ci(mg_off));
    defer _ = mlx.mlx_array_free(mgo_t);
    const mus_t = try makeScalarI32(s, ci(mu_stride));
    defer _ = mlx.mlx_array_free(mus_t);
    const muo_t = try makeScalarI32(s, ci(mu_off));
    defer _ = mlx.mlx_array_free(muo_t);

    const out_shape = [_]c_int{ ci(l), ci(n) };
    var outs: [1]A = undefined;
    try metal_def.launch(
        s,
        &lora_pair_swiglu_def,
        &.{ base_g, base_u, mid_g, mid_u, b_g, b_u, sg_t, su_t, lim_t, fl_t, mgs_t, mgo_t, mus_t, muo_t },
        &.{.{ .shape = &out_shape, .dt = out_dtype }},
        .{ 128 * ((n + 127) / 128), 1, (l + 3) / 4 },
        .{ 128, 1, 1 },
        &.{},
        &.{
            .{ .name = "TG", .dt = tg },
            .{ .name = "TU", .dt = tu },
            .{ .name = "WG", .dt = wg },
            .{ .name = "WU", .dt = wu },
            .{ .name = "OT", .dt = out_dtype },
        },
        &outs,
    );
    return outs[0];
}

/// Fused gate+up LoRA up-projection + `.trainer`/`.sushi` rounding + clamped SwiGLU in 1 dispatch.
/// Bit-exact to `2x loraUpAddInto(..., out_dtype) + clampedSwiglu(g, u, swiglu_limit) + astype(out_dtype)`.
pub fn loraUpPairSwiglu(
    s: S,
    base_g: A,
    base_u: A,
    mid_g: A,
    mid_u: A,
    b_g: A,
    b_u: A,
    scale_g: f32,
    scale_u: f32,
    round_g: Round,
    round_u: Round,
    swiglu_limit: f32,
    out_dtype: mlx.mlx_dtype,
) Error!A {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("loop_loraUpPairSwiglu", @TypeOf(loraUpPairSwiglu), .{ s, base_g, base_u, mid_g, mid_u, b_g, b_u, scale_g, scale_u, round_g, round_u, swiglu_limit, out_dtype });
    const mgsh = mlx.getShape(mid_g);
    const mush = mlx.getShape(mid_u);
    const bgsh = mlx.getShape(b_g);
    const bush = mlx.getShape(b_u);
    if (mgsh.len != 2 or mush.len != 2 or bgsh.len != 2 or bush.len != 2) return error.TensorShape;
    if (mgsh[1] <= 0 or mush[1] <= 0 or mgsh[1] != bgsh[0] or mush[1] != bush[0]) return error.TensorShape;
    return loraUpPairSwigluImpl(
        s,
        base_g,
        base_u,
        mid_g,
        mid_u,
        @intCast(mgsh[1]),
        0,
        @intCast(mush[1]),
        0,
        b_g,
        b_u,
        scale_g,
        scale_u,
        round_g,
        round_u,
        swiglu_limit,
        out_dtype,
    );
}

/// Zero-slice variant of `loraUpPairSwiglu` reading `mid[:, 0..r0]` (gate) and `mid[:, r0..r0+r1]` (up)
/// directly from a stacked `[L, r0 + r1]` f32 `mid` tensor with zero `mlx_slice` copies.
pub fn loraUpPairSwigluStacked(
    s: S,
    base_g: A,
    base_u: A,
    mid: A,
    r0: usize,
    b_g: A,
    b_u: A,
    scale_g: f32,
    scale_u: f32,
    round_g: Round,
    round_u: Round,
    swiglu_limit: f32,
    out_dtype: mlx.mlx_dtype,
) Error!A {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("loop_loraUpPairSwigluStacked", @TypeOf(loraUpPairSwigluStacked), .{ s, base_g, base_u, mid, r0, b_g, b_u, scale_g, scale_u, round_g, round_u, swiglu_limit, out_dtype });
    const msh = mlx.getShape(mid);
    const bgsh = mlx.getShape(b_g);
    const bush = mlx.getShape(b_u);
    if (msh.len != 2 or bgsh.len != 2 or bush.len != 2) return error.TensorShape;
    if (bgsh[0] <= 0 or bush[0] <= 0 or r0 != @as(usize, @intCast(bgsh[0]))) return error.TensorShape;
    const r_tot = r0 + @as(usize, @intCast(bush[0]));
    if (msh[1] != ci(r_tot)) return error.TensorShape;
    return loraUpPairSwigluImpl(
        s,
        base_g,
        base_u,
        mid,
        mid,
        r_tot,
        0,
        r_tot,
        r0,
        b_g,
        b_u,
        scale_g,
        scale_u,
        round_g,
        round_u,
        swiglu_limit,
        out_dtype,
    );
}

/// Fused LoRA up-add + RMSNorm (`[L, N]`) in 1 dispatch for `N <= 8192` (register-cached, 1 reduction
/// barrier), with clean fallback to `loraUpAdd + mlx_fast_rms_norm` for `N > 8192`.
pub fn loraUpAddRmsNorm(
    s: S,
    base: A,
    mid: A,
    b: A,
    scale: f32,
    round: Round,
    norm_w: A,
    eps: f32,
    out_dtype: mlx.mlx_dtype,
) Error!A {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("loop_loraUpAddRmsNorm", @TypeOf(loraUpAddRmsNorm), .{ s, base, mid, b, scale, round, norm_w, eps, out_dtype });
    const dt = mlx.mlx_array_dtype(base);
    const wdt = mlx.mlx_array_dtype(b);
    const nw_dt = mlx.mlx_array_dtype(norm_w);
    if (!isFloatDtype(dt) or !isFloatDtype(wdt) or !isFloatDtype(nw_dt) or !isFloatDtype(out_dtype)) {
        return core.refusing("loraUpAddRmsNorm requires float16/bfloat16/float32 operands", error.TensorDtype);
    }
    try requireF32(mid);

    const bsh = mlx.getShape(base);
    const msh = mlx.getShape(mid);
    const wsh = mlx.getShape(b);
    const nsh = mlx.getShape(norm_w);
    if (bsh.len != 2 or msh.len != 2 or wsh.len != 2 or nsh.len != 1) return error.TensorShape;
    if (bsh[0] <= 0 or bsh[1] <= 0 or msh[1] <= 0) return error.TensorShape;
    if (msh[0] != bsh[0] or wsh[0] != msh[1] or wsh[1] != bsh[1] or nsh[0] != bsh[1]) return error.TensorShape;

    const l: usize = @intCast(bsh[0]);
    const n: usize = @intCast(bsh[1]);
    if (n > rmsnorm_fast_max_n) {
        const y = try loraUpAdd(s, base, mid, b, scale, round, out_dtype);
        defer _ = mlx.mlx_array_free(y);
        const normed = try opRmsNorm(s, y, norm_w, eps);
        if (mlx.mlx_array_dtype(normed) == out_dtype) return normed;
        defer _ = mlx.mlx_array_free(normed);
        return opAstype(s, normed, out_dtype);
    }

    const sc_t = try makeScalarF32(s, scale);
    defer _ = mlx.mlx_array_free(sc_t);
    const fl_t = try makeScalarI32(s, if (round == .sushi) 1 else 0);
    defer _ = mlx.mlx_array_free(fl_t);
    const eps_t = try makeScalarF32(s, eps);
    defer _ = mlx.mlx_array_free(eps_t);

    const out_shape = [_]c_int{ ci(l), ci(n) };
    if (mlx.engine.isEnabled() and core.isStream(s) and core.isOurs(base) and core.isOurs(mid) and core.isOurs(b) and core.isOurs(norm_w) and l <= joined_rows_cap and n >= 512) {
        const ntg: usize = (n + 127) / 128;
        if (l <= core.counter_words and l * ntg <= core.counter_page_words - core.counter_words) {
            const ctr_shape = [_]c_int{core.counter_page_words};
            const scope = mlx.engine.enter(s);
            defer scope.end();
            var outs: [2]A = undefined;
            try metal_def.launchCounted(
                s,
                &lora_up_rmsnorm_mt_def,
                &.{ base, mid, b, norm_w, sc_t, fl_t, eps_t },
                &.{
                    .{ .shape = &out_shape, .dt = out_dtype },
                    .{ .shape = &ctr_shape, .dt = .uint32 },
                },
                .{ 128 * ntg, l, 1 },
                .{ 128, 1, 1 },
                &.{.{ .name = "CTR_OFF", .v = core.counter_words }},
                &.{
                    .{ .name = "T", .dt = dt },
                    .{ .name = "WT", .dt = wdt },
                    .{ .name = "NW", .dt = nw_dt },
                    .{ .name = "OT", .dt = out_dtype },
                },
                &outs,
            );
            _ = mlx.mlx_array_free(outs[1]);
            return outs[0];
        }
    }

    const cap: c_int = if (n <= 2048) 8 else if (n <= 4096) 16 else 32;
    var outs: [1]A = undefined;
    try metal_def.launch(
        s,
        &lora_up_rmsnorm_def,
        &.{ base, mid, b, norm_w, sc_t, fl_t, eps_t },
        &.{.{ .shape = &out_shape, .dt = out_dtype }},
        .{ 256, l, 1 },
        .{ 256, 1, 1 },
        &.{.{ .name = "CAP", .v = cap }},
        &.{
            .{ .name = "T", .dt = dt },
            .{ .name = "WT", .dt = wdt },
            .{ .name = "NW", .dt = nw_dt },
            .{ .name = "OT", .dt = out_dtype },
        },
        &outs,
    );
    return outs[0];
}

fn validateExpand(expand: HcExpand, l: usize, n: usize) !usize {
    const xdt = mlx.mlx_array_dtype(expand.x);
    if (!isFloatDtype(xdt)) return core.refusing("loraAddExpand requires float16/bfloat16/float32 expand stream", error.TensorDtype);
    try requireF32(expand.post);
    try requireF32(expand.comb);
    const xsh = mlx.getShape(expand.x);
    const psh = mlx.getShape(expand.post);
    const csh = mlx.getShape(expand.comb);
    if (xsh.len != 3 or psh.len != 2 or csh.len != 3) return error.TensorShape;
    if (xsh[0] != ci(l) or xsh[1] <= 0 or xsh[1] > ci(expand_max_hc) or xsh[2] != ci(n)) return error.TensorShape;
    if (psh[0] != ci(l) or psh[1] != xsh[1]) return error.TensorShape;
    if (csh[0] != ci(l) or csh[1] != xsh[1] or csh[2] != xsh[1]) return error.TensorShape;
    return @intCast(xsh[1]);
}

fn loraUpAddExpandDispatch(s: S, base: A, mid: A, b: A, scale: f32, round: Round, expand: HcExpand, l: usize, n: usize, hc: usize) !A {
    const dt = mlx.mlx_array_dtype(base);
    const wdt = mlx.mlx_array_dtype(b);
    const xdt = mlx.mlx_array_dtype(expand.x);
    const sc_t = try makeScalarF32(s, scale);
    defer _ = mlx.mlx_array_free(sc_t);
    const fl_t = try makeScalarI32(s, if (round == .sushi) 1 else 0);
    defer _ = mlx.mlx_array_free(fl_t);

    const out_shape = [_]c_int{ ci(l), ci(hc), ci(n) };
    var outs: [1]A = undefined;
    try metal_def.launch(
        s,
        &lora_up_expand_def,
        &.{ base, mid, b, expand.x, expand.post, expand.comb, sc_t, fl_t },
        &.{.{ .shape = &out_shape, .dt = xdt }},
        .{ 128 * ((n + 127) / 128), 1, (l + 3) / 4 },
        .{ 128, 1, 1 },
        &.{.{ .name = "HC", .v = ci(hc) }},
        &.{
            .{ .name = "T", .dt = dt },
            .{ .name = "WT", .dt = wdt },
            .{ .name = "XT", .dt = xdt },
        },
        &outs,
    );
    return outs[0];
}

/// Fused 2-dispatch LoRA (`loraDown` + `loraUpAddExpandDispatch`) with HC stream expand (`[L, HC, N]`).
/// When `pair.zero` or `pair.scale == 0.0`, skips `loraDown` and expands `base` directly in 1 dispatch.
pub fn loraAddExpand(s: S, base: A, x_in: A, pair: LoraPair, expand: HcExpand) Error!A {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("loop_loraAddExpand", @TypeOf(loraAddExpand), .{ s, base, x_in, pair, expand });
    const dt = mlx.mlx_array_dtype(base);
    const in_dt = mlx.mlx_array_dtype(x_in);
    const xdt = mlx.mlx_array_dtype(expand.x);
    if (!isFloatDtype(dt) or !isFloatDtype(in_dt) or !isFloatDtype(xdt)) {
        return core.refusing("loraAddExpand requires float16/bfloat16/float32 activation operands", error.TensorDtype);
    }
    if (pair.out_dtype) |odt| {
        if (odt != xdt) return core.refusing("loraAddExpand pair.out_dtype must match expand.x dtype", error.TensorDtype);
    }
    if (!isFloatDtype(mlx.mlx_array_dtype(pair.a_t)) or mlx.mlx_array_dtype(pair.a_t) != mlx.mlx_array_dtype(pair.b)) {
        return core.refusing("loraAddExpand requires matching float16/bfloat16/float32 adapter weights", error.TensorDtype);
    }

    const xsh = mlx.getShape(x_in);
    const bsh = mlx.getShape(base);
    const ash = mlx.getShape(pair.a_t);
    const pbsh = mlx.getShape(pair.b);
    if (xsh.len != 2 or bsh.len != 2 or ash.len != 2 or pbsh.len != 2) return error.TensorShape;
    if (xsh[0] <= 0 or xsh[1] <= 0 or bsh[1] <= 0 or ash[0] <= 0) return error.TensorShape;
    if (bsh[0] != xsh[0] or ash[1] != xsh[1] or pbsh[0] != ash[0] or pbsh[1] != bsh[1]) return error.TensorShape;

    const l: usize = @intCast(bsh[0]);
    const n: usize = @intCast(bsh[1]);
    const hc = try validateExpand(expand, l, n);
    if (pair.zero or pair.scale == 0.0) {
        return loraUpAddExpandDispatch(s, base, expand.post, pair.b, 0.0, pair.round, expand, l, n, hc);
    }

    const mid = try loraDown(s, x_in, pair.a_t);
    defer _ = mlx.mlx_array_free(mid);
    return loraUpAddExpandDispatch(s, base, mid, pair.b, pair.scale, pair.round, expand, l, n, hc);
}

pub fn loraUpAddRopeImpl(
    s: S,
    base: A,
    mid: A,
    b: A,
    scale: f32,
    round: Round,
    freqs: A,
    pos: A,
    head_dim: usize,
    rope_dim: usize,
    out_dtype: ?mlx.mlx_dtype,
    in_place: bool,
) Error!A {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("loop_loraUpAddRopeImpl", @TypeOf(loraUpAddRopeImpl), .{ s, base, mid, b, scale, round, freqs, pos, head_dim, rope_dim, out_dtype, in_place });
    const dt = mlx.mlx_array_dtype(base);
    const wdt = mlx.mlx_array_dtype(b);
    const out_dt = out_dtype orelse dt;
    if (!isFloatDtype(dt) or !isFloatDtype(wdt) or !isFloatDtype(out_dt)) {
        return core.refusing("loraUpAddRope requires float16/bfloat16/float32 operands", error.TensorDtype);
    }
    try requireF32(mid);
    try requireF32(freqs);
    if (mlx.mlx_array_dtype(pos) != .int32) {
        return core.refusing("loraUpAddRope requires int32 pos tensor", error.TensorDtype);
    }

    const bsh = mlx.getShape(base);
    const msh = mlx.getShape(mid);
    const wsh = mlx.getShape(b);
    const fsh = mlx.getShape(freqs);
    const psh = mlx.getShape(pos);
    if (bsh.len != 2 or msh.len != 2 or wsh.len != 2 or fsh.len != 1 or psh.len != 1) return error.TensorShape;
    if (bsh[0] <= 0 or bsh[1] <= 0 or msh[1] <= 0) return error.TensorShape;
    if (msh[0] != bsh[0] or wsh[0] != msh[1] or wsh[1] != bsh[1] or psh[0] != bsh[0]) return error.TensorShape;
    if (head_dim == 0 or head_dim % 2 != 0 or rope_dim == 0 or rope_dim % 2 != 0 or rope_dim > head_dim) return error.TensorShape;
    const l: usize = @intCast(bsh[0]);
    const n: usize = @intCast(bsh[1]);
    if (n % head_dim != 0 or fsh[0] != ci(rope_dim / 2)) return error.TensorShape;

    const sc_t = try makeScalarF32(s, scale);
    defer _ = mlx.mlx_array_free(sc_t);
    const fl_t = try makeScalarI32(s, if (round == .sushi) 1 else 0);
    defer _ = mlx.mlx_array_free(fl_t);
    const hd_t = try makeScalarI32(s, ci(head_dim));
    defer _ = mlx.mlx_array_free(hd_t);
    const rd_t = try makeScalarI32(s, ci(rope_dim));
    defer _ = mlx.mlx_array_free(rd_t);

    const into: ?A = if (in_place and canWriteInto(s, base, out_dt)) base else null;
    var outs: [1]A = undefined;
    try metal_def.launch(
        s,
        &lora_up_rope_def,
        &.{ base, mid, b, freqs, pos, sc_t, fl_t, hd_t, rd_t },
        &.{.{ .shape = bsh, .dt = out_dt, .into = into }},
        .{ 128 * ((n + 127) / 128), 1, (l + 3) / 4 },
        .{ 128, 1, 1 },
        &.{},
        &.{
            .{ .name = "T", .dt = dt },
            .{ .name = "WT", .dt = wdt },
            .{ .name = "OT", .dt = out_dt },
        },
        &outs,
    );
    return outs[0];
}

/// Fused 2D LoRA up-add + adjacent-pair tail-RoPE (`[L, H * head_dim]`) in 1 dispatch, bit-exact to
/// `loraUpAdd(..., out_dtype)` followed by `ropeTailInPlace` (fresh output).
pub fn loraUpAddRope(
    s: S,
    base: A,
    mid: A,
    b: A,
    scale: f32,
    round: Round,
    freqs: A,
    pos: A,
    head_dim: usize,
    rope_dim: usize,
    out_dtype: ?mlx.mlx_dtype,
) !A {
    return loraUpAddRopeImpl(s, base, mid, b, scale, round, freqs, pos, head_dim, rope_dim, out_dtype, false);
}

/// In-place variant of `loraUpAddRope` writing directly over `base` when `out_dt == dtype(base)` and `base`
/// is a sole-owned row-contiguous Cooler tensor (0-B output allocation; safe because partner exchange stays in registers).
pub fn loraUpAddRopeInto(
    s: S,
    base: A,
    mid: A,
    b: A,
    scale: f32,
    round: Round,
    freqs: A,
    pos: A,
    head_dim: usize,
    rope_dim: usize,
    out_dtype: ?mlx.mlx_dtype,
) !A {
    return loraUpAddRopeImpl(s, base, mid, b, scale, round, freqs, pos, head_dim, rope_dim, out_dtype, true);
}

// ── Public fused workspace entry ops ──

/// Single-pass vectorized `entry_norm_concat` emitting both `cat: [L, hc, 2*D]` (or `[L, 2*D]`)
/// and `stats: [L, hc, 3]` (`[rms_s, rms_a, s_scale]` in `.float32`).
/// Optional `norm_s_w`/`norm_a_w` MUST be `.float32`; `fallback_f32` avoids dummy allocation when null.
pub fn entryNormConcat(
    s: S,
    anchor: A,
    prev: A,
    norm_s_w: ?A,
    norm_a_w: ?A,
    out_dtype: mlx.mlx_dtype,
    s_hat_mode: SHatMode,
    eps: f32,
    fallback_f32: ?A,
) Error!EntryNormResult {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("loop_entryNormConcat", @TypeOf(entryNormConcat), .{ s, anchor, prev, norm_s_w, norm_a_w, out_dtype, s_hat_mode, eps, fallback_f32 });
    const dt = mlx.mlx_array_dtype(anchor);
    if (!isFloatDtype(dt) or mlx.mlx_array_dtype(prev) != dt or !isFloatDtype(out_dtype)) return core.refusing("entryNormConcat requires matching float16/bfloat16/float32 operands", error.TensorDtype);
    if (!sameShape(anchor, prev)) return error.TensorShape;
    const sh = try parseStreamShape(anchor);
    const ns_mode = try normWeightMode(norm_s_w, sh.hc, sh.d);
    const na_mode = try normWeightMode(norm_a_w, sh.hc, sh.d);

    const a3 = try asStream3(s, anchor, sh);
    defer _ = mlx.mlx_array_free(a3);
    const p3 = try asStream3(s, prev, sh);
    defer _ = mlx.mlx_array_free(p3);

    const fb: A = if (fallback_f32) |f| blk: {
        try requireF32(f);
        break :blk f;
    } else a3;
    const nsw = norm_s_w orelse fb;
    const naw = norm_a_w orelse fb;
    const nw_dt = mlx.mlx_array_dtype(nsw);
    const naw_dt = mlx.mlx_array_dtype(naw);

    const eps_t = try makeScalarF32(s, eps);
    defer _ = mlx.mlx_array_free(eps_t);
    const modes_u: u32 = ns_mode | (na_mode << 2) | (if (s_hat_mode == .mul_ref_rms) @as(u32, 16) else 0);
    const modes_t = try makeScalarI32(s, @bitCast(modes_u));
    defer _ = mlx.mlx_array_free(modes_t);

    const cat_shape = [_]c_int{ ci(sh.l), ci(sh.hc), ci(2 * sh.d) };
    const stats_shape = [_]c_int{ ci(sh.l), ci(sh.hc), 3 };
    var outs: [2]A = undefined;
    try metal_def.launch(
        s,
        &entry_norm_concat_def,
        &.{ a3, p3, nsw, naw, eps_t, modes_t },
        &.{
            .{ .shape = &cat_shape, .dt = out_dtype },
            .{ .shape = &stats_shape, .dt = .float32 },
        },
        .{ 256, sh.hc, sh.l },
        .{ 256, 1, 1 },
        &.{},
        &.{
            .{ .name = "T", .dt = dt },
            .{ .name = "OT", .dt = out_dtype },
            .{ .name = "NSW", .dt = nw_dt },
            .{ .name = "NAW", .dt = naw_dt },
        },
        &outs,
    );
    if (!sh.was_2d) return .{ .cat = outs[0], .stats = outs[1] };
    errdefer _ = mlx.mlx_array_free(outs[1]);
    defer _ = mlx.mlx_array_free(outs[0]);
    const cat2 = try opReshape(s, outs[0], &.{ ci(sh.l), ci(2 * sh.d) });
    return .{ .cat = cat2, .stats = outs[1] };
}

/// Computes Stage 1 `acc: [L, hc, D]` (`.float32`) and `part_ss: [L, hc, n_tiles]` for
/// `v4` `delta_rms_match` via full-GPU `up_proj_ss` (`TILE_M = 1` for `L <= 32`, `TILE_M = 4`
/// for `L > 32`), preserving full `f32` `mid` and `f32` accumulation across every weight dtype
/// (zero down-casting, zero weight copy, zero transpose/contiguous copy).
fn deltaRmsStage1(
    s: S,
    mid: A,
    b: A,
    wdt: mlx.mlx_dtype,
    grouped_b: bool,
    sh: Shape3,
) !struct { acc: A, part_ss: A } {
    const out_shape = [_]c_int{ ci(sh.l), ci(sh.hc), ci(sh.d) };
    const n_tiles: usize = (sh.d + 127) / 128;
    const tile_m: usize = if (sh.l > joined_rows_cap) 4 else 1;
    const hc_t = try makeScalarI32(s, ci(sh.hc));
    defer _ = mlx.mlx_array_free(hc_t);
    const pss_shape = [_]c_int{ ci(sh.l), ci(sh.hc), ci(n_tiles) };
    var st1: [2]A = undefined;
    try metal_def.launch(
        s,
        &up_proj_ss_def,
        &.{ mid, b, hc_t },
        &.{
            .{ .shape = &out_shape, .dt = .float32 },
            .{ .shape = &pss_shape, .dt = .float32 },
        },
        .{ 128 * n_tiles, sh.hc, (sh.l + tile_m - 1) / tile_m },
        .{ 128, 1, 1 },
        &.{
            .{ .name = "GROUPED_W", .v = @intFromBool(grouped_b) },
            .{ .name = "TILE_M", .v = ci(tile_m) },
        },
        &.{.{ .name = "WT", .dt = wdt }},
        &st1,
    );
    return .{ .acc = st1[0], .part_ss = st1[1] };
}

const EntryUpSpec = struct {
    dt: mlx.mlx_dtype,
    wdt: mlx.mlx_dtype,
    sh: Shape3,
    grouped_b: bool,
    flags: u32,
};

fn validateEntryUpMix(anchor: A, prev: A, stats: A, mid: A, e: EntryBuffers) !EntryUpSpec {
    const dt = mlx.mlx_array_dtype(anchor);
    const wdt = mlx.mlx_array_dtype(e.b);
    if (!isFloatDtype(dt) or mlx.mlx_array_dtype(prev) != dt or !isFloatDtype(wdt)) return core.refusing("entryUpMix requires float16/bfloat16/float32 operands", error.TensorDtype);
    try requireF32(stats);
    try requireF32(mid);
    if (!sameShape(anchor, prev)) return error.TensorShape;
    const sh = try parseStreamShape(anchor);
    const gs_hc = try gatePerHc(e.gs, sh.hc, sh.d);
    const gm_hc = try gatePerHc(e.gm, sh.hc, sh.d);
    const norm_mode = try normWeightMode(e.norm_s_w, sh.hc, sh.d);

    const bsh = mlx.getShape(e.b);
    const msh = mlx.getShape(mid);
    const ssh = mlx.getShape(stats);
    if (msh.len != 3 or msh[0] != ci(sh.l) or (msh[1] != ci(sh.hc) and msh[1] != 1) or msh[2] <= 0) return error.TensorShape;
    if (ssh.len != 3 or ssh[0] != ci(sh.l) or ssh[1] != ci(sh.hc) or ssh[2] != 3) return error.TensorShape;
    const grouped_b = bsh.len == 3;
    if (grouped_b) {
        if (bsh[0] != ci(sh.hc) or bsh[1] != msh[2] or bsh[2] != ci(sh.d)) return error.TensorShape;
    } else if (bsh.len == 2) {
        if (bsh[0] != msh[2] or bsh[1] != ci(sh.d)) return error.TensorShape;
    } else return error.TensorShape;

    var flags: u32 = 0;
    if (e.s_hat_mode == .mul_ref_rms) flags |= 1;
    if (e.gs_is_tanh) flags |= 2;
    if (gs_hc) flags |= 4;
    if (gm_hc) flags |= 8;
    flags |= (norm_mode & 3) << 4;

    return .{ .dt = dt, .wdt = wdt, .sh = sh, .grouped_b = grouped_b, .flags = flags };
}

/// Fused workspace entry up-projection + mix (`mid @ b` + `T(af + g_s * (s_hat - af) + gm * delta)`)
/// using precomputed `stats: [L, hc, 3]`: zero `delta` DRAM buffer and zero RMS recomputation.
pub fn entryUpMix(s: S, anchor: A, prev: A, stats: A, mid: A, e: EntryBuffers) Error!A {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("loop_entryUpMix", @TypeOf(entryUpMix), .{ s, anchor, prev, stats, mid, e });
    const sp = try validateEntryUpMix(anchor, prev, stats, mid, e);
    const sh = sp.sh;
    const dt = sp.dt;
    const wdt = sp.wdt;

    const a3_owned: ?A = if (sh.was_2d) try opReshape(s, anchor, &.{ ci(sh.l), 1, ci(sh.d) }) else null;
    defer if (a3_owned) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const a3: A = a3_owned orelse anchor;
    const p3_owned: ?A = if (sh.was_2d) try opReshape(s, prev, &.{ ci(sh.l), 1, ci(sh.d) }) else null;
    defer if (p3_owned) |p| {
        _ = mlx.mlx_array_free(p);
    };
    const p3: A = p3_owned orelse prev;

    const fl_t = try makeScalarI32(s, @bitCast(sp.flags));
    defer _ = mlx.mlx_array_free(fl_t);

    const out_shape = [_]c_int{ ci(sh.l), ci(sh.hc), ci(sh.d) };
    var outs: [1]A = undefined;
    if (e.delta_rms_match) {
        const st1 = try deltaRmsStage1(s, mid, e.b, wdt, sp.grouped_b, sh);
        defer _ = mlx.mlx_array_free(st1.acc);
        defer _ = mlx.mlx_array_free(st1.part_ss);
        const eps_t = try makeScalarF32(s, e.eps);
        defer _ = mlx.mlx_array_free(eps_t);
        try metal_def.launch(
            s,
            &up_mix_rms_def,
            &.{ a3, p3, st1.acc, st1.part_ss, e.gs, e.gm, e.norm_s_w orelse e.gs, stats, fl_t, eps_t },
            &.{.{ .shape = &out_shape, .dt = dt }},
            .{ 256, sh.hc, sh.l },
            .{ 256, 1, 1 },
            &.{.{ .name = "MODE", .v = 0 }},
            &.{ .{ .name = "T", .dt = dt }, .{ .name = "OT", .dt = dt } },
            &outs,
        );
    } else {
        const sc_t = try makeScalarF32(s, 0.0);
        defer _ = mlx.mlx_array_free(sc_t);
        try metal_def.launch(
            s,
            &loop_proj_def,
            &.{ a3, p3, mid, e.b, e.gs, e.gm, e.norm_s_w orelse e.gs, stats, sc_t, fl_t, sc_t },
            &.{.{ .shape = &out_shape, .dt = dt }},
            .{ 128 * ((sh.d + 127) / 128), sh.hc, (sh.l + 3) / 4 },
            .{ 128, 1, 1 },
            &.{
                .{ .name = "OP", .v = 1 },
                .{ .name = "LAYOUT", .v = 1 },
                .{ .name = "GROUPED_W", .v = @intFromBool(sp.grouped_b) },
                .{ .name = "TILE_M", .v = 4 },
            },
            &.{ .{ .name = "T", .dt = dt }, .{ .name = "WT", .dt = wdt }, .{ .name = "OT", .dt = dt }, .{ .name = "FT", .dt = .float32 } },
            &outs,
        );
    }
    if (!sh.was_2d) return outs[0];
    defer _ = mlx.mlx_array_free(outs[0]);
    return opReshape(s, outs[0], &.{ ci(sh.l), ci(sh.d) });
}

/// Direct-destination variant of `entryUpMix`: writes `L * hc * D` output elements directly into the start of
/// pre-allocated sole Cooler buffer `out` (`size(out) >= L * hc * D`, `dtype(out) == dtype(anchor)`) via
/// `metal_def.launchInPlace` using the exact same precompiled PSOs (zero intermediate allocation, zero GPU copy).
/// Returns `false` without mutating `out` when `s` is not the Cooler stream or `out` is not sole/row-contiguous.
pub fn entryUpMixInto(s: S, out: A, anchor: A, prev: A, stats: A, mid: A, e: EntryBuffers) Error!bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("loop_entryUpMixInto", @TypeOf(entryUpMixInto), .{ s, out, anchor, prev, stats, mid, e });
    const sp = try validateEntryUpMix(anchor, prev, stats, mid, e);
    const sh = sp.sh;
    const dt = sp.dt;
    const wdt = sp.wdt;
    const n_elems = sh.l * sh.hc * sh.d;
    if (out.ctx == null) return error.TensorShape;
    if (mlx.mlx_array_dtype(out) != dt) return core.refusing("entryUpMixInto destination dtype must match anchor", error.TensorDtype);
    if (mlx.mlx_array_size(out) < n_elems) return error.TensorShape;

    const a3_owned: ?A = if (sh.was_2d) try opReshape(s, anchor, &.{ ci(sh.l), 1, ci(sh.d) }) else null;
    defer if (a3_owned) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const a3: A = a3_owned orelse anchor;
    const p3_owned: ?A = if (sh.was_2d) try opReshape(s, prev, &.{ ci(sh.l), 1, ci(sh.d) }) else null;
    defer if (p3_owned) |p| {
        _ = mlx.mlx_array_free(p);
    };
    const p3: A = p3_owned orelse prev;

    const out_shape = [_]c_int{ ci(sh.l), ci(sh.hc), ci(sh.d) };
    if (!canWriteDest(s, out, n_elems, dt)) return false;
    const aliases_in = sharesStore(out, a3) or sharesStore(out, p3);
    if (aliases_in and !std.mem.eql(c_int, mlx.getShape(out), &out_shape)) return false;

    const fl_t = try makeScalarI32(s, @bitCast(sp.flags));
    defer _ = mlx.mlx_array_free(fl_t);

    if (e.delta_rms_match) {
        const st1 = try deltaRmsStage1(s, mid, e.b, wdt, sp.grouped_b, sh);
        defer _ = mlx.mlx_array_free(st1.acc);
        defer _ = mlx.mlx_array_free(st1.part_ss);
        const eps_t = try makeScalarF32(s, e.eps);
        defer _ = mlx.mlx_array_free(eps_t);
        const ins = [_]A{ a3, p3, st1.acc, st1.part_ss, e.gs, e.gm, e.norm_s_w orelse e.gs, stats, fl_t, eps_t };
        if (aliases_in) {
            var outs: [1]A = undefined;
            try metal_def.launch(
                s,
                &up_mix_rms_def,
                &ins,
                &.{.{ .shape = &out_shape, .dt = dt, .into = out }},
                .{ 256, sh.hc, sh.l },
                .{ 256, 1, 1 },
                &.{.{ .name = "MODE", .v = 0 }},
                &.{ .{ .name = "T", .dt = dt }, .{ .name = "OT", .dt = dt } },
                &outs,
            );
            _ = mlx.mlx_array_free(outs[0]);
            return true;
        }
        return metal_def.launchInPlace(
            s,
            &up_mix_rms_def,
            &ins,
            &.{.{ .shape = &out_shape, .dt = dt }},
            .{ 256, sh.hc, sh.l },
            .{ 256, 1, 1 },
            &.{.{ .name = "MODE", .v = 0 }},
            &.{ .{ .name = "T", .dt = dt }, .{ .name = "OT", .dt = dt } },
            &.{out},
        );
    }
    const sc_t = try makeScalarF32(s, 0.0);
    defer _ = mlx.mlx_array_free(sc_t);
    const ins = [_]A{ a3, p3, mid, e.b, e.gs, e.gm, e.norm_s_w orelse e.gs, stats, sc_t, fl_t, sc_t };
    const tmpls = [_]metal_def.Tmpl{
        .{ .name = "OP", .v = 1 },
        .{ .name = "LAYOUT", .v = 1 },
        .{ .name = "GROUPED_W", .v = @intFromBool(sp.grouped_b) },
        .{ .name = "TILE_M", .v = 4 },
    };
    const dts = [_]metal_def.TDtype{ .{ .name = "T", .dt = dt }, .{ .name = "WT", .dt = wdt }, .{ .name = "OT", .dt = dt }, .{ .name = "FT", .dt = .float32 } };
    if (aliases_in) {
        var outs: [1]A = undefined;
        try metal_def.launch(
            s,
            &loop_proj_def,
            &ins,
            &.{.{ .shape = &out_shape, .dt = dt, .into = out }},
            .{ 128 * ((sh.d + 127) / 128), sh.hc, (sh.l + 3) / 4 },
            .{ 128, 1, 1 },
            &tmpls,
            &dts,
            &outs,
        );
        _ = mlx.mlx_array_free(outs[0]);
        return true;
    }
    return metal_def.launchInPlace(
        s,
        &loop_proj_def,
        &ins,
        &.{.{ .shape = &out_shape, .dt = dt }},
        .{ 128 * ((sh.d + 127) / 128), sh.hc, (sh.l + 3) / 4 },
        .{ 128, 1, 1 },
        &tmpls,
        &dts,
        &.{out},
    );
}

/// Fused 3-dispatch workspace entry: `entryNormConcat` -> `loraDownStream` -> `entryUpMix`.
/// Zero `delta` DRAM buffer, zero RMS recomputation, zero transposes, zero per-call weight casts.
pub fn entryApply(s: S, anchor: A, prev: A, e: EntryBuffers) Error!A {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("loop_entryApply", @TypeOf(entryApply), .{ s, anchor, prev, e });
    const act_dt = mlx.mlx_array_dtype(anchor);
    const wdt = mlx.mlx_array_dtype(e.a_t);
    if (!isFloatDtype(act_dt) or mlx.mlx_array_dtype(prev) != act_dt) return core.refusing("entryApply requires matching float16/bfloat16/float32 streams", error.TensorDtype);
    if (!isFloatDtype(wdt) or mlx.mlx_array_dtype(e.b) != wdt) return core.refusing("entryApply requires matching float16/bfloat16/float32 entry weights", error.TensorDtype);
    if (!sameShape(anchor, prev)) return error.TensorShape;
    try requireF32(e.gs);
    try requireF32(e.gm);
    const sh = try parseStreamShape(anchor);

    const a3_owned: ?A = if (sh.was_2d) try opReshape(s, anchor, &.{ ci(sh.l), 1, ci(sh.d) }) else null;
    defer if (a3_owned) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const a3: A = a3_owned orelse anchor;
    const p3_owned: ?A = if (sh.was_2d) try opReshape(s, prev, &.{ ci(sh.l), 1, ci(sh.d) }) else null;
    defer if (p3_owned) |p| {
        _ = mlx.mlx_array_free(p);
    };
    const p3: A = p3_owned orelse prev;

    // Keep cat in wdt (f32 for f32 weights, bf16/f16 for native weights) so f32 weights
    // preserve exact f32 reference precision with a single round to activation dtype at the output.
    const cat_dt: mlx.mlx_dtype = wdt;
    const norm = try entryNormConcat(s, a3, p3, e.norm_s_w, e.norm_a_w, cat_dt, e.s_hat_mode, e.eps, e.gs);
    defer norm.deinit();

    const mid = try loraDownStream(s, norm.cat, e.a_t);
    defer _ = mlx.mlx_array_free(mid);

    const out3 = try entryUpMix(s, a3, p3, norm.stats, mid, e);
    if (!sh.was_2d) return out3;
    defer _ = mlx.mlx_array_free(out3);
    return opReshape(s, out3, &.{ ci(sh.l), ci(sh.d) });
}

/// Direct-destination variant of `entryApply`: writes the final `[L, hc, D]` (or `[L, D]`) stream directly
/// into pre-allocated sole Cooler buffer `out` via `entryUpMixInto` (zero intermediate output allocation,
/// zero trailing GPU copy). Returns `false` before launching any dispatch if `out` is not eligible.
pub fn entryApplyInto(s: S, out: A, anchor: A, prev: A, e: EntryBuffers) Error!bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("loop_entryApplyInto", @TypeOf(entryApplyInto), .{ s, out, anchor, prev, e });
    const act_dt = mlx.mlx_array_dtype(anchor);
    const wdt = mlx.mlx_array_dtype(e.a_t);
    if (!isFloatDtype(act_dt) or mlx.mlx_array_dtype(prev) != act_dt or out.ctx == null or mlx.mlx_array_dtype(out) != act_dt)
        return core.refusing("entryApplyInto requires matching float16/bfloat16/float32 streams", error.TensorDtype);
    if (!isFloatDtype(wdt) or mlx.mlx_array_dtype(e.b) != wdt)
        return core.refusing("entryApplyInto requires matching float16/bfloat16/float32 entry weights", error.TensorDtype);
    if (!sameShape(anchor, prev)) return error.TensorShape;
    try requireF32(e.gs);
    try requireF32(e.gm);
    const sh = try parseStreamShape(anchor);
    const n_elems = sh.l * sh.hc * sh.d;
    if (mlx.mlx_array_size(out) < n_elems) return error.TensorShape;

    const a3_owned: ?A = if (sh.was_2d) try opReshape(s, anchor, &.{ ci(sh.l), 1, ci(sh.d) }) else null;
    defer if (a3_owned) |a| {
        _ = mlx.mlx_array_free(a);
    };
    const a3: A = a3_owned orelse anchor;
    const p3_owned: ?A = if (sh.was_2d) try opReshape(s, prev, &.{ ci(sh.l), 1, ci(sh.d) }) else null;
    defer if (p3_owned) |p| {
        _ = mlx.mlx_array_free(p);
    };
    const p3: A = p3_owned orelse prev;

    if (!canWriteDest(s, out, n_elems, act_dt)) return false;
    const out_shape = [_]c_int{ ci(sh.l), ci(sh.hc), ci(sh.d) };
    if ((sharesStore(out, a3) or sharesStore(out, p3)) and !std.mem.eql(c_int, mlx.getShape(out), &out_shape)) return false;

    const cat_dt: mlx.mlx_dtype = wdt;
    const norm = try entryNormConcat(s, a3, p3, e.norm_s_w, e.norm_a_w, cat_dt, e.s_hat_mode, e.eps, e.gs);
    defer norm.deinit();

    const mid = try loraDownStream(s, norm.cat, e.a_t);
    defer _ = mlx.mlx_array_free(mid);

    return entryUpMixInto(s, out, a3, p3, norm.stats, mid, e);
}

// ── Public fused cross-pass mixer ops ──

/// Single-pass vectorized zero-centered RMSNorm: `cast<out_dtype>((f32(x) / rms(f32(x))) * (1 + w))`.
pub fn rmsNormOnePlus(s: S, x: A, norm_w: ?A, out_dtype: mlx.mlx_dtype, eps: f32, fallback_f32: ?A) Error!A {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("loop_rmsNormOnePlus", @TypeOf(rmsNormOnePlus), .{ s, x, norm_w, out_dtype, eps, fallback_f32 });
    const dt = mlx.mlx_array_dtype(x);
    if (!isFloatDtype(dt) or !isFloatDtype(out_dtype)) return core.refusing("rmsNormOnePlus requires float16/bfloat16/float32 operands", error.TensorDtype);
    const sh = try parseStreamShape(x);
    const norm_mode = try normWeightMode(norm_w, sh.hc, sh.d);

    const x3 = try asStream3(s, x, sh);
    defer _ = mlx.mlx_array_free(x3);

    const w_buf: A = if (norm_w) |w|
        w
    else if (fallback_f32) |f| blk: {
        try requireF32(f);
        break :blk f;
    } else x3;
    const w_dt = mlx.mlx_array_dtype(w_buf);

    const eps_t = try makeScalarF32(s, eps);
    defer _ = mlx.mlx_array_free(eps_t);
    const zero_t = try makeScalarF32(s, 0.0);
    defer _ = mlx.mlx_array_free(zero_t);
    const mode_t = try makeScalarI32(s, @bitCast(norm_mode));
    defer _ = mlx.mlx_array_free(mode_t);

    const out_shape = [_]c_int{ ci(sh.l), ci(sh.hc), ci(sh.d) };
    var outs: [1]A = undefined;
    try metal_def.launch(
        s,
        &loop_proj_def,
        &.{ x3, x3, w_buf, x3, w_buf, w_buf, w_buf, w_buf, zero_t, mode_t, eps_t },
        &.{.{ .shape = &out_shape, .dt = out_dtype }},
        .{ 256, sh.hc, sh.l },
        .{ 256, 1, 1 },
        &.{
            .{ .name = "OP", .v = 4 },
            .{ .name = "LAYOUT", .v = 1 },
            .{ .name = "GROUPED_W", .v = 0 },
            .{ .name = "TILE_M", .v = 1 },
        },
        &.{ .{ .name = "T", .dt = dt }, .{ .name = "WT", .dt = dt }, .{ .name = "OT", .dt = out_dtype }, .{ .name = "FT", .dt = w_dt } },
        &outs,
    );
    if (!sh.was_2d) return outs[0];
    defer _ = mlx.mlx_array_free(outs[0]);
    return opReshape(s, outs[0], &.{ ci(sh.l), ci(sh.d) });
}

pub fn crossUpMixImpl(s: S, h_cur: A, mid: A, b: A, one_plus_dk: A, gamma: A, in_place: bool, opts: CrossUpOpts) Error!A {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("loop_crossUpMixImpl", @TypeOf(crossUpMixImpl), .{ s, h_cur, mid, b, one_plus_dk, gamma, in_place, opts });
    const dt = mlx.mlx_array_dtype(h_cur);
    const wdt = mlx.mlx_array_dtype(b);
    if (!isFloatDtype(dt) or !isFloatDtype(wdt)) return core.refusing("crossUpMix requires float16/bfloat16/float32 operands", error.TensorDtype);
    try requireF32(mid);
    const sh = try parseStreamShape(h_cur);
    const dk_mode = try crossCoeffMode(one_plus_dk, sh.hc, sh.d);
    const gm_mode = try crossCoeffMode(gamma, sh.hc, sh.d);

    const msh = mlx.getShape(mid);
    if (msh.len != 3 or msh[0] != ci(sh.l) or (msh[1] != ci(sh.hc) and msh[1] != 1) or msh[2] <= 0) return error.TensorShape;
    const bsh = mlx.getShape(b);
    const grouped_b = bsh.len == 3;
    if (grouped_b) {
        if (bsh[0] != ci(sh.hc) or bsh[1] != msh[2] or bsh[2] != ci(sh.d)) return error.TensorShape;
    } else if (bsh.len == 2) {
        if (bsh[0] != msh[2] or bsh[1] != ci(sh.d)) return error.TensorShape;
    } else return error.TensorShape;

    // Evaluate in-place eligibility before creating any temporary views so sole-owned `h_cur`
    // keeps `store.refs == 1` when `!sh.was_2d`.
    const into: ?A = if (in_place and !sh.was_2d and canWriteInto(s, h_cur, dt)) h_cur else null;
    const h3_owned: ?A = if (sh.was_2d) try opReshape(s, h_cur, &.{ ci(sh.l), 1, ci(sh.d) }) else null;
    defer if (h3_owned) |h| {
        _ = mlx.mlx_array_free(h);
    };
    const h3: A = h3_owned orelse h_cur;

    const fl_t = try makeScalarI32(s, @bitCast(dk_mode | (gm_mode << 2)));
    defer _ = mlx.mlx_array_free(fl_t);

    const out_shape = [_]c_int{ ci(sh.l), ci(sh.hc), ci(sh.d) };
    var outs: [1]A = undefined;
    if (opts.delta_rms_match) {
        const st1 = try deltaRmsStage1(s, mid, b, wdt, grouped_b, sh);
        defer _ = mlx.mlx_array_free(st1.acc);
        defer _ = mlx.mlx_array_free(st1.part_ss);
        const eps_t = try makeScalarF32(s, opts.eps);
        defer _ = mlx.mlx_array_free(eps_t);
        try metal_def.launch(
            s,
            &up_mix_rms_def,
            &.{ h3, h3, st1.acc, st1.part_ss, one_plus_dk, gamma, mid, mid, fl_t, eps_t },
            &.{.{ .shape = &out_shape, .dt = dt, .into = into }},
            .{ 256, sh.hc, sh.l },
            .{ 256, 1, 1 },
            &.{.{ .name = "MODE", .v = 1 }},
            &.{ .{ .name = "T", .dt = dt }, .{ .name = "OT", .dt = dt } },
            &outs,
        );
    } else {
        const sc_t = try makeScalarF32(s, 0.0);
        defer _ = mlx.mlx_array_free(sc_t);
        try metal_def.launch(
            s,
            &loop_proj_def,
            &.{ h3, h3, mid, b, one_plus_dk, gamma, mid, mid, sc_t, fl_t, sc_t },
            &.{.{ .shape = &out_shape, .dt = dt, .into = into }},
            .{ 128 * ((sh.d + 127) / 128), sh.hc, (sh.l + 3) / 4 },
            .{ 128, 1, 1 },
            &.{
                .{ .name = "OP", .v = 2 },
                .{ .name = "LAYOUT", .v = 1 },
                .{ .name = "GROUPED_W", .v = @intFromBool(grouped_b) },
                .{ .name = "TILE_M", .v = 4 },
            },
            &.{ .{ .name = "T", .dt = dt }, .{ .name = "WT", .dt = wdt }, .{ .name = "OT", .dt = dt }, .{ .name = "FT", .dt = .float32 } },
            &outs,
        );
    }
    if (!sh.was_2d) return outs[0];
    defer _ = mlx.mlx_array_free(outs[0]);
    return opReshape(s, outs[0], &.{ ci(sh.l), ci(sh.d) });
}

/// Fused cross-pass up-projection + residual mix (`mid @ b` + `one_plus_dk * h_cur + gamma * delta`),
/// reusing `OP=2` so callers with flattened multi-stream down-projections pay zero extra kernels.
pub fn crossUpMix(s: S, h_cur: A, mid: A, b: A, one_plus_dk: A, gamma: A) !A {
    return crossUpMixImpl(s, h_cur, mid, b, one_plus_dk, gamma, false, .{});
}

/// Fused cross-pass up-projection + residual mix with optional `v4` `delta_rms_match`.
pub fn crossUpMixWith(s: S, h_cur: A, mid: A, b: A, one_plus_dk: A, gamma: A, opts: CrossUpOpts) !A {
    return crossUpMixImpl(s, h_cur, mid, b, one_plus_dk, gamma, false, opts);
}

/// Fused cross-pass up-projection + residual mix writing in place over `h_cur` when eligible.
pub fn crossUpMixInto(s: S, h_cur: A, mid: A, b: A, one_plus_dk: A, gamma: A) !A {
    return crossUpMixImpl(s, h_cur, mid, b, one_plus_dk, gamma, true, .{});
}

/// Fused cross-pass up-projection + residual mix with optional `v4` `delta_rms_match`, writing in place over `h_cur` when eligible.
pub fn crossUpMixIntoWith(s: S, h_cur: A, mid: A, b: A, one_plus_dk: A, gamma: A, opts: CrossUpOpts) !A {
    return crossUpMixImpl(s, h_cur, mid, b, one_plus_dk, gamma, true, opts);
}

pub fn crossMixImpl(s: S, h_cur: A, m_src: A, p: CrossMixBuffers, in_place: bool) Error!A {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("loop_crossMixImpl", @TypeOf(crossMixImpl), .{ s, h_cur, m_src, p, in_place });
    const dt = mlx.mlx_array_dtype(h_cur);
    const wdt = mlx.mlx_array_dtype(p.a_t);
    if (!isFloatDtype(dt) or mlx.mlx_array_dtype(m_src) != dt) return core.refusing("crossMix requires matching float16/bfloat16/float32 streams", error.TensorDtype);
    if (!isFloatDtype(wdt) or mlx.mlx_array_dtype(p.b) != wdt) return core.refusing("crossMix requires matching float16/bfloat16/float32 weights", error.TensorDtype);
    if (!sameShape(h_cur, m_src)) return error.TensorShape;
    const sh = try parseStreamShape(h_cur);

    const u_dt: mlx.mlx_dtype = wdt;
    const u = blk: {
        const m3 = try asStream3(s, m_src, sh);
        defer _ = mlx.mlx_array_free(m3);
        break :blk try rmsNormOnePlus(s, m3, p.norm_w, u_dt, p.eps, p.one_plus_dk);
    };
    defer _ = mlx.mlx_array_free(u);

    const mid = try loraDownStream(s, u, p.a_t);
    defer _ = mlx.mlx_array_free(mid);

    return crossUpMixImpl(s, h_cur, mid, p.b, p.one_plus_dk, p.gamma, in_place, .{ .delta_rms_match = p.delta_rms_match, .eps = p.eps });
}

/// Fused 3-dispatch cross-pass residual mixer (`rmsNormOnePlus` -> `loraDownStream` -> `cross_up_mix`).
pub fn crossMix(s: S, h_cur: A, m_src: A, p: CrossMixBuffers) !A {
    return crossMixImpl(s, h_cur, m_src, p, false);
}

/// Fused 3-dispatch cross-pass residual mixer writing in place over `h_cur` when eligible (0-B output allocation).
pub fn crossMixInto(s: S, h_cur: A, m_src: A, p: CrossMixBuffers) !A {
    return crossMixImpl(s, h_cur, m_src, p, true);
}

// ── Public single-pass vectorized LoopCD-Hidden ──

/// LoopCD-Hidden with per-row `thinking_mask` (per-stream RMS, `eps = 1e-6`).
pub fn loopCdHidden(s: S, final_h: A, ref_h: A, omega: f32, thinking_mask: u32) !A {
    return loopCdHiddenMode(s, final_h, ref_h, omega, thinking_mask, .per_stream, 1e-6);
}

/// Direct-destination LoopCD-Hidden with per-row `thinking_mask` (per-stream RMS, `eps = 1e-6`).
pub fn loopCdHiddenInto(s: S, out: A, final_h: A, ref_h: A, omega: f32, thinking_mask: u32) !bool {
    return loopCdHiddenModeInto(s, out, final_h, ref_h, omega, thinking_mask, .per_stream, 1e-6);
}

/// LoopCD-Hidden with configurable RMS scope (`.per_stream` over `dim` or `.global` over `hc * dim`).
/// Short-circuits on host with 0 GPU dispatches when `omega == 0` or `thinking_mask == 0`.
pub fn loopCdHiddenMode(s: S, final_h: A, ref_h: A, omega: f32, thinking_mask: u32, rms_mode: CdRmsMode, eps: f32) Error!A {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("loop_loopCdHiddenMode", @TypeOf(loopCdHiddenMode), .{ s, final_h, ref_h, omega, thinking_mask, rms_mode, eps });
    const dt = mlx.mlx_array_dtype(final_h);
    if (!isFloatDtype(dt) or mlx.mlx_array_dtype(ref_h) != dt) return core.refusing("loopCdHidden requires matching float16/bfloat16/float32 streams", error.TensorDtype);
    if (!sameShape(final_h, ref_h)) return error.TensorShape;
    const sh = try parseStreamShape(final_h);

    if (omega == 0.0 or thinking_mask == 0) return opShare(final_h);

    const s_dim: usize = if (rms_mode == .per_stream) sh.hc else 1;
    const w_dim: usize = if (rms_mode == .per_stream) sh.d else sh.hc * sh.d;
    const need_reshape = sh.was_2d or rms_mode != .per_stream;

    const f3_owned: ?A = if (need_reshape) try opReshape(s, final_h, &.{ ci(sh.l), ci(s_dim), ci(w_dim) }) else null;
    defer if (f3_owned) |f| {
        _ = mlx.mlx_array_free(f);
    };
    const f3: A = f3_owned orelse final_h;
    const r3_owned: ?A = if (need_reshape) try opReshape(s, ref_h, &.{ ci(sh.l), ci(s_dim), ci(w_dim) }) else null;
    defer if (r3_owned) |r| {
        _ = mlx.mlx_array_free(r);
    };
    const r3: A = r3_owned orelse ref_h;

    const eps_t = try makeScalarF32(s, eps);
    defer _ = mlx.mlx_array_free(eps_t);
    const omega_t = try makeScalarF32(s, omega);
    defer _ = mlx.mlx_array_free(omega_t);
    const mask_t = try makeScalarI32(s, @bitCast(thinking_mask));
    defer _ = mlx.mlx_array_free(mask_t);

    const out_shape = [_]c_int{ ci(sh.l), ci(s_dim), ci(w_dim) };
    var outs: [1]A = undefined;
    try metal_def.launch(
        s,
        &loop_proj_def,
        &.{ f3, r3, f3, f3, f3, f3, f3, f3, omega_t, mask_t, eps_t },
        &.{.{ .shape = &out_shape, .dt = dt }},
        .{ 256, s_dim, sh.l },
        .{ 256, 1, 1 },
        &.{
            .{ .name = "OP", .v = 5 },
            .{ .name = "LAYOUT", .v = 1 },
            .{ .name = "GROUPED_W", .v = 0 },
            .{ .name = "TILE_M", .v = 1 },
        },
        &.{ .{ .name = "T", .dt = dt }, .{ .name = "WT", .dt = dt }, .{ .name = "OT", .dt = dt }, .{ .name = "FT", .dt = dt } },
        &outs,
    );
    if (!need_reshape) return outs[0];
    defer _ = mlx.mlx_array_free(outs[0]);
    if (sh.was_2d) return opReshape(s, outs[0], &.{ ci(sh.l), ci(sh.d) });
    return opReshape(s, outs[0], &.{ ci(sh.l), ci(sh.hc), ci(sh.d) });
}

/// Direct-destination variant of `loopCdHiddenMode`: writes `L * hc * D` output elements directly into
/// pre-allocated sole Cooler buffer `out` via `metal_def.launchInPlace` using the exact same precompiled
/// `OP=5` PSO (zero intermediate allocation, zero trailing GPU copy). When `omega == 0` or `thinking_mask == 0`,
/// short-circuits with 0 dispatches if `out` aliases `final_h`, or copies `final_h` into `out` via `OP=5`.
pub fn loopCdHiddenModeInto(s: S, out: A, final_h: A, ref_h: A, omega: f32, thinking_mask: u32, rms_mode: CdRmsMode, eps: f32) Error!bool {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("loop_loopCdHiddenModeInto", @TypeOf(loopCdHiddenModeInto), .{ s, out, final_h, ref_h, omega, thinking_mask, rms_mode, eps });
    const dt = mlx.mlx_array_dtype(final_h);
    if (!isFloatDtype(dt) or mlx.mlx_array_dtype(ref_h) != dt or out.ctx == null or mlx.mlx_array_dtype(out) != dt)
        return core.refusing("loopCdHiddenInto requires matching float16/bfloat16/float32 streams", error.TensorDtype);
    if (!sameShape(final_h, ref_h)) return error.TensorShape;
    const sh = try parseStreamShape(final_h);
    const n_elems = sh.l * sh.hc * sh.d;
    if (mlx.mlx_array_size(out) < n_elems) return error.TensorShape;

    if ((omega == 0.0 or thinking_mask == 0) and
        mlx.engine.isStream(s) and mlx.engine.isOurs(out) and mlx.engine.isOurs(final_h))
    {
        const out_t = core.of(out);
        const fin_t = core.of(final_h);
        if (out_t.store == fin_t.store and out_t.offset == fin_t.offset and
            out_t.rowContiguous() and fin_t.rowContiguous() and
            !out_t.repeats() and !fin_t.repeats() and
            out_t.pending == null and fin_t.pending == null)
        {
            return true;
        }
    }

    const s_dim: usize = if (rms_mode == .per_stream) sh.hc else 1;
    const w_dim: usize = if (rms_mode == .per_stream) sh.d else sh.hc * sh.d;
    const need_reshape = sh.was_2d or rms_mode != .per_stream;

    const f3_owned: ?A = if (need_reshape) try opReshape(s, final_h, &.{ ci(sh.l), ci(s_dim), ci(w_dim) }) else null;
    defer if (f3_owned) |f| {
        _ = mlx.mlx_array_free(f);
    };
    const f3: A = f3_owned orelse final_h;
    const r3_owned: ?A = if (need_reshape) try opReshape(s, ref_h, &.{ ci(sh.l), ci(s_dim), ci(w_dim) }) else null;
    defer if (r3_owned) |r| {
        _ = mlx.mlx_array_free(r);
    };
    const r3: A = r3_owned orelse ref_h;

    const out_shape = [_]c_int{ ci(sh.l), ci(s_dim), ci(w_dim) };
    if (!canWriteDest(s, out, n_elems, dt)) return false;
    const aliases_in = sharesStore(out, f3) or sharesStore(out, r3);
    if (aliases_in and !std.mem.eql(c_int, mlx.getShape(out), &out_shape)) return false;

    const eps_t = try makeScalarF32(s, eps);
    defer _ = mlx.mlx_array_free(eps_t);
    const omega_t = try makeScalarF32(s, omega);
    defer _ = mlx.mlx_array_free(omega_t);
    const mask_t = try makeScalarI32(s, @bitCast(thinking_mask));
    defer _ = mlx.mlx_array_free(mask_t);

    const ins = [_]A{ f3, r3, f3, f3, f3, f3, f3, f3, omega_t, mask_t, eps_t };
    const tmpls = [_]metal_def.Tmpl{
        .{ .name = "OP", .v = 5 },
        .{ .name = "LAYOUT", .v = 1 },
        .{ .name = "GROUPED_W", .v = 0 },
        .{ .name = "TILE_M", .v = 1 },
    };
    const dts = [_]metal_def.TDtype{ .{ .name = "T", .dt = dt }, .{ .name = "WT", .dt = dt }, .{ .name = "OT", .dt = dt }, .{ .name = "FT", .dt = dt } };
    if (aliases_in) {
        var outs: [1]A = undefined;
        try metal_def.launch(
            s,
            &loop_proj_def,
            &ins,
            &.{.{ .shape = &out_shape, .dt = dt, .into = out }},
            .{ 256, s_dim, sh.l },
            .{ 256, 1, 1 },
            &tmpls,
            &dts,
            &outs,
        );
        _ = mlx.mlx_array_free(outs[0]);
        return true;
    }
    return metal_def.launchInPlace(
        s,
        &loop_proj_def,
        &ins,
        &.{.{ .shape = &out_shape, .dt = dt }},
        .{ 256, s_dim, sh.l },
        .{ 256, 1, 1 },
        &tmpls,
        &dts,
        &.{out},
    );
}

// ── Pipeline pre-warming (0 late pipelines after core.seal()) ──

/// Pre-warms every decode (`L <= 32`), wide prefill (`L > 32`, `TILE_M = 4` + native matmul),
/// in-place, 2D, stream, and grouped-3D loop PSO for activation `dtype` and both `f32` and
/// native-`dtype` weights so `0` late pipelines ever fire after `core.seal()`.
pub fn warmLoopPipelines(s: S, dtype: mlx.mlx_dtype) Error!void {
    if (comptime split.call_cooler_extern) return cooler_call.callTyped("loop_warmLoopPipelines", @TypeOf(warmLoopPipelines), .{ s, dtype });
    if (!isFloatDtype(dtype)) return core.refusing("warmLoopPipelines requires float16/bfloat16/float32 dtype", error.TensorDtype);
    const l_one: usize = 1;
    const l_dec: usize = 2;
    const l_pf: usize = joined_rows_cap + 4;
    const hc: usize = 2;
    const d: usize = 16;
    const r: usize = 4;

    var buf_x: [l_pf * hc * d]f32 = @splat(0.25);
    var buf_g: [hc * d]f32 = @splat(0.1);
    var buf_w: [d]f32 = @splat(0.0);
    var buf_ea2: [r * 2 * d]f32 = @splat(0.05);
    var buf_ea3: [hc * r * 2 * d]f32 = @splat(0.05);
    var buf_eb2: [r * d]f32 = @splat(0.05);
    var buf_eb3: [hc * r * d]f32 = @splat(0.05);
    var buf_la2: [r * d]f32 = @splat(0.05);
    var buf_la3: [hc * r * d]f32 = @splat(0.05);

    const makeF32 = struct {
        fn f(st: S, data: []const f32, shape: []const c_int) !A {
            const host = mlx.engine.enter(st);
            defer host.end();
            return mlx.newData(data.ptr, shape, .float32);
        }
    }.f;

    const x1_f32 = try makeF32(s, &buf_x, &.{ l_one, hc, d });
    defer _ = mlx.mlx_array_free(x1_f32);
    const xd_f32 = try makeF32(s, &buf_x, &.{ l_dec, hc, d });
    defer _ = mlx.mlx_array_free(xd_f32);
    const xp_f32 = try makeF32(s, &buf_x, &.{ l_pf, hc, d });
    defer _ = mlx.mlx_array_free(xp_f32);
    const g_f32 = try makeF32(s, &buf_g, &.{ hc, d });
    defer _ = mlx.mlx_array_free(g_f32);
    const w_f32 = try makeF32(s, &buf_w, &.{d});
    defer _ = mlx.mlx_array_free(w_f32);
    const ea2_f32 = try makeF32(s, &buf_ea2, &.{ r, 2 * d });
    defer _ = mlx.mlx_array_free(ea2_f32);
    const ea3_f32 = try makeF32(s, &buf_ea3, &.{ hc, r, 2 * d });
    defer _ = mlx.mlx_array_free(ea3_f32);
    const eb2_f32 = try makeF32(s, &buf_eb2, &.{ r, d });
    defer _ = mlx.mlx_array_free(eb2_f32);
    const eb3_f32 = try makeF32(s, &buf_eb3, &.{ hc, r, d });
    defer _ = mlx.mlx_array_free(eb3_f32);
    const la2_f32 = try makeF32(s, &buf_la2, &.{ r, d });
    defer _ = mlx.mlx_array_free(la2_f32);
    const la3_f32 = try makeF32(s, &buf_la3, &.{ hc, r, d });
    defer _ = mlx.mlx_array_free(la3_f32);

    const x1 = try opAstype(s, x1_f32, dtype);
    defer _ = mlx.mlx_array_free(x1);
    const xd = try opAstype(s, xd_f32, dtype);
    defer _ = mlx.mlx_array_free(xd);
    const xp = try opAstype(s, xp_f32, dtype);
    defer _ = mlx.mlx_array_free(xp);
    const x1_2_f32 = try makeF32(s, buf_x[0..d], &.{ 1, d });
    defer _ = mlx.mlx_array_free(x1_2_f32);
    const x1_2 = try opAstype(s, x1_2_f32, dtype);
    defer _ = mlx.mlx_array_free(x1_2);
    const xd2 = try opReshape(s, xd, &.{ l_dec * hc, d });
    defer _ = mlx.mlx_array_free(xd2);
    const xp2 = try opReshape(s, xp, &.{ l_pf * hc, d });
    defer _ = mlx.mlx_array_free(xp2);
    const x1_g = try opReshape(s, x1, &.{ hc, l_one, d });
    defer _ = mlx.mlx_array_free(x1_g);
    const xd_g = try opReshape(s, xd, &.{ hc, l_dec, d });
    defer _ = mlx.mlx_array_free(xd_g);
    const xp_g = try opReshape(s, xp, &.{ hc, l_pf, d });
    defer _ = mlx.mlx_array_free(xp_g);

    // Warm cd_hidden (OP=5).
    {
        const y = try loopCdHidden(s, xd, xd, 0.5, 0xFFFF_FFFF);
        _ = mlx.mlx_array_free(y);
    }

    // Warm both f32-weight and native-dtype-weight PSOs across decode/verify (L=1, L=2 -> TILE_M=1) and wide prefill (L=36 -> TILE_M=4 / NAX matmul).
    const w_dtypes: []const mlx.mlx_dtype = if (dtype == .float32) &.{.float32} else &.{ .float32, dtype };
    for (w_dtypes) |wdt| {
        const ea2 = try opAstype(s, ea2_f32, wdt);
        defer _ = mlx.mlx_array_free(ea2);
        const ea3 = try opAstype(s, ea3_f32, wdt);
        defer _ = mlx.mlx_array_free(ea3);
        const eb2 = try opAstype(s, eb2_f32, wdt);
        defer _ = mlx.mlx_array_free(eb2);
        const eb3 = try opAstype(s, eb3_f32, wdt);
        defer _ = mlx.mlx_array_free(eb3);
        const la2 = try opAstype(s, la2_f32, wdt);
        defer _ = mlx.mlx_array_free(la2);
        const la3 = try opAstype(s, la3_f32, wdt);
        defer _ = mlx.mlx_array_free(la3);

        for ([_]A{ x1, xd, xp }) |xs| {
            // Entry 2D and grouped 3D (standard + v4 delta_rms_match).
            const e2 = try entryApply(s, xs, xs, .{ .gs = g_f32, .gm = g_f32, .a_t = ea2, .b = eb2 });
            _ = mlx.mlx_array_free(e2);
            const e3 = try entryApply(s, xs, xs, .{ .gs = g_f32, .gm = g_f32, .a_t = ea3, .b = eb3, .norm_s_w = w_f32, .norm_a_w = w_f32, .s_hat_mode = .mul_ref_rms, .gs_is_tanh = true });
            _ = mlx.mlx_array_free(e3);
            const e2_rms = try entryApply(s, xs, xs, .{ .gs = g_f32, .gm = g_f32, .a_t = ea2, .b = eb2, .delta_rms_match = true });
            _ = mlx.mlx_array_free(e2_rms);
            const e3_rms = try entryApply(s, xs, xs, .{ .gs = g_f32, .gm = g_f32, .a_t = ea3, .b = eb3, .norm_s_w = w_f32, .norm_a_w = w_f32, .s_hat_mode = .mul_ref_rms, .gs_is_tanh = true, .delta_rms_match = true });
            _ = mlx.mlx_array_free(e3_rms);
            // CrossMix 2D and grouped 3D (standard + v4 delta_rms_match).
            const c2 = try crossMix(s, xs, xs, .{ .a_t = la2, .b = eb2, .one_plus_dk = g_f32, .gamma = g_f32, .norm_w = w_f32 });
            _ = mlx.mlx_array_free(c2);
            const c3 = try crossMix(s, xs, xs, .{ .a_t = la3, .b = eb3, .one_plus_dk = g_f32, .gamma = g_f32, .norm_w = w_f32 });
            _ = mlx.mlx_array_free(c3);
            const c2_rms = try crossMix(s, xs, xs, .{ .a_t = la2, .b = eb2, .one_plus_dk = g_f32, .gamma = g_f32, .norm_w = w_f32, .delta_rms_match = true });
            _ = mlx.mlx_array_free(c2_rms);
            const c3_rms = try crossMix(s, xs, xs, .{ .a_t = la3, .b = eb3, .one_plus_dk = g_f32, .gamma = g_f32, .norm_w = w_f32, .delta_rms_match = true });
            _ = mlx.mlx_array_free(c3_rms);
            // Stream-layout 2D LoRA.
            const ls = try loraAdd(s, xs, xs, .{ .a_t = la2, .b = eb2, .scale = 0.5, .round = .sushi });
            _ = mlx.mlx_array_free(ls);
        }
        // Warm mid_hc == 1 broadcast wide-prefill delta_rms_match (grouped NAX broadcast + 2D TILE_M=4 fallback).
        {
            const mid1_pf = try opZeros(s, &.{ l_pf, 1, r }, .float32);
            defer _ = mlx.mlx_array_free(mid1_pf);
            const c_bcast_g = try crossUpMixWith(s, xp, mid1_pf, eb3, g_f32, g_f32, .{ .delta_rms_match = true });
            _ = mlx.mlx_array_free(c_bcast_g);
            const c_bcast_2 = try crossUpMixWith(s, xp, mid1_pf, eb2, g_f32, g_f32, .{ .delta_rms_match = true });
            _ = mlx.mlx_array_free(c_bcast_2);
        }
        // 2D and grouped 3D LoRA (decode L<=32 TILE_M=1 + prefill L>32 TILE_M=4/matmul, trainer + sushi, fresh + in-place + f32->dtype trainer).
        for ([_]A{ x1_2, xd2, xp2 }) |x2| {
            const o1 = try loraAdd(s, x2, x2, .{ .a_t = la2, .b = eb2, .scale = 0.5, .round = .trainer });
            _ = mlx.mlx_array_free(o1);
            const o2 = try loraAdd(s, x2, x2, .{ .a_t = la2, .b = eb2, .scale = 0.5, .round = .sushi });
            _ = mlx.mlx_array_free(o2);
        }
        if (dtype != .float32) {
            const x2_f32 = try opReshape(s, xd_f32, &.{ l_dec * hc, d });
            defer _ = mlx.mlx_array_free(x2_f32);
            const xg_f32 = try opReshape(s, xd_f32, &.{ hc, l_dec, d });
            defer _ = mlx.mlx_array_free(xg_f32);
            const o_tr2 = try loraAdd(s, x2_f32, xd2, .{ .a_t = la2, .b = eb2, .scale = 0.5, .round = .trainer, .out_dtype = dtype });
            _ = mlx.mlx_array_free(o_tr2);
            const o_trg = try loraAdd(s, xg_f32, xd_g, .{ .a_t = la3, .b = eb3, .scale = 0.5, .round = .trainer, .out_dtype = dtype });
            _ = mlx.mlx_array_free(o_trg);
        }
        for ([_]A{ x1_g, xd_g, xp_g }) |xg| {
            const o3 = try loraAdd(s, xg, xg, .{ .a_t = la3, .b = eb3, .scale = 0.5, .round = .trainer });
            _ = mlx.mlx_array_free(o3);
        }
        // Grouped row-major output (Opt #4a).
        {
            const o_rm = try loraAddRowMajor(s, xd_g, xd_g, .{ .a_t = la3, .b = eb3, .scale = 0.5, .round = .sushi });
            _ = mlx.mlx_array_free(o_rm);
        }
        // Fused gate+up LoRA + clamped SwiGLU (Opt #2) & LoRA up-add + tail-RoPE (Lever D).
        {
            const mid2 = try loraDown(s, xd2, la2);
            defer _ = mlx.mlx_array_free(mid2);
            const sw = try loraUpPairSwiglu(s, xd2, xd2, mid2, mid2, eb2, eb2, 0.5, 0.5, .sushi, .sushi, 7.0, dtype);
            _ = mlx.mlx_array_free(sw);
            const freqs_w = try makeF32(s, buf_w[0..4], &.{4});
            defer _ = mlx.mlx_array_free(freqs_w);
            const pos_w = blk_pos: {
                var pv: [l_dec * hc]i32 = undefined;
                for (&pv, 0..) |*v, i| v.* = @intCast(i);
                const host = mlx.engine.enter(s);
                defer host.end();
                break :blk_pos try mlx.newData(&pv, &.{l_dec * hc}, .int32);
            };
            defer _ = mlx.mlx_array_free(pos_w);
            const rp_su = try loraUpAddRope(s, xd2, mid2, eb2, 0.5, .sushi, freqs_w, pos_w, d, 8, dtype);
            _ = mlx.mlx_array_free(rp_su);
            if (dtype != .float32) {
                const x2_f32 = try opReshape(s, xd_f32, &.{ l_dec * hc, d });
                defer _ = mlx.mlx_array_free(x2_f32);
                const sw_tr = try loraUpPairSwiglu(s, x2_f32, x2_f32, mid2, mid2, eb2, eb2, 0.5, 0.5, .trainer, .trainer, 7.0, dtype);
                _ = mlx.mlx_array_free(sw_tr);
                const rp_tr = try loraUpAddRope(s, x2_f32, mid2, eb2, 0.5, .trainer, freqs_w, pos_w, d, 8, dtype);
                _ = mlx.mlx_array_free(rp_tr);
            }
            // Counted split-K loraDown (`sushi_loop_lora_down_splitk`, K >= 1024, L <= joined_rows_cap)
            // across all 4 valid (LAYOUT, GROUPED_W) pairs for both f32 and native-dtype weights.
            if (mlx.engine.isEnabled() and core.isStream(s)) {
                const x2_1k = try opZeros(s, &.{ 1, 1024 }, dtype);
                defer _ = mlx.mlx_array_free(x2_1k);
                const xs_1k = try opZeros(s, &.{ 1, hc, 1024 }, dtype);
                defer _ = mlx.mlx_array_free(xs_1k);
                const xg_1k = try opZeros(s, &.{ hc, 1, 1024 }, dtype);
                defer _ = mlx.mlx_array_free(xg_1k);
                const a2_1k = try opZeros(s, &.{ r, 1024 }, wdt);
                defer _ = mlx.mlx_array_free(a2_1k);
                const a3_1k = try opZeros(s, &.{ hc, r, 1024 }, wdt);
                defer _ = mlx.mlx_array_free(a3_1k);
                const d0 = try loraDown(s, x2_1k, a2_1k);
                _ = mlx.mlx_array_free(d0);
                const d1 = try loraDownStream(s, xs_1k, a2_1k);
                _ = mlx.mlx_array_free(d1);
                const d2 = try loraDownStream(s, xs_1k, a3_1k);
                _ = mlx.mlx_array_free(d2);
                const d3 = try loraDown(s, xg_1k, a3_1k);
                _ = mlx.mlx_array_free(d3);
                // `entryApply`/`entryApplyInto`/`crossMixImpl` keep normalized inputs in `wdt` (`.float32` on
                // f32-weight adapters), so warm `T = .float32, WT = .float32` split-K even when `dtype != .float32`.
                if (wdt == .float32 and dtype != .float32) {
                    const x2_1k_f32 = try opZeros(s, &.{ 1, 1024 }, .float32);
                    defer _ = mlx.mlx_array_free(x2_1k_f32);
                    const xs_1k_f32 = try opZeros(s, &.{ 1, hc, 1024 }, .float32);
                    defer _ = mlx.mlx_array_free(xs_1k_f32);
                    const xg_1k_f32 = try opZeros(s, &.{ hc, 1, 1024 }, .float32);
                    defer _ = mlx.mlx_array_free(xg_1k_f32);
                    const df0 = try loraDown(s, x2_1k_f32, a2_1k);
                    _ = mlx.mlx_array_free(df0);
                    const df1 = try loraDownStream(s, xs_1k_f32, a2_1k);
                    _ = mlx.mlx_array_free(df1);
                    const df2 = try loraDownStream(s, xs_1k_f32, a3_1k);
                    _ = mlx.mlx_array_free(df2);
                    const df3 = try loraDown(s, xg_1k_f32, a3_1k);
                    _ = mlx.mlx_array_free(df3);
                }
            }
            // Fused LoRA up-add + RMSNorm (Opt #3 + multi-TG counted P2-B):
            // - N=16 warms 1-TG CAP=8;
            // - L=1, N=512 warms multi-TG counted `sushi_loop_lora_up_rmsnorm_mt`;
            // - L=33 (L > joined_rows_cap), N=2064/4112 warms 1-TG CAP=16/32 fallback.
            const w_dt = try opAstype(s, w_f32, dtype);
            defer _ = mlx.mlx_array_free(w_dt);
            const nw_list: []const A = if (dtype == .float32) &.{w_f32} else &.{ w_dt, w_f32 };
            for (nw_list) |nw| {
                const rn = try loraUpAddRmsNorm(s, xd2, mid2, eb2, 0.5, .sushi, nw, 1e-6, dtype);
                _ = mlx.mlx_array_free(rn);
                if (dtype != .float32) {
                    const x2_f32 = try opReshape(s, xd_f32, &.{ l_dec * hc, d });
                    defer _ = mlx.mlx_array_free(x2_f32);
                    const rn_tr = try loraUpAddRmsNorm(s, x2_f32, mid2, eb2, 0.5, .trainer, nw, 1e-6, dtype);
                    _ = mlx.mlx_array_free(rn_tr);
                }
            }
            const rn_specs = [_]struct { l: c_int, n: c_int }{
                .{ .l = 1, .n = 512 },
                .{ .l = ci(joined_rows_cap + 1), .n = 2064 },
                .{ .l = ci(joined_rows_cap + 1), .n = 4112 },
            };
            for (rn_specs) |rs| {
                const wb = try opZeros(s, &.{ rs.l, rs.n }, dtype);
                defer _ = mlx.mlx_array_free(wb);
                const wm = try opZeros(s, &.{ rs.l, 1 }, .float32);
                defer _ = mlx.mlx_array_free(wm);
                const wbw = try opZeros(s, &.{ 1, rs.n }, wdt);
                defer _ = mlx.mlx_array_free(wbw);
                const wnw_dt = try opZeros(s, &.{rs.n}, dtype);
                defer _ = mlx.mlx_array_free(wnw_dt);
                const rn_w = try loraUpAddRmsNorm(s, wb, wm, wbw, 0.5, .sushi, wnw_dt, 1e-6, dtype);
                _ = mlx.mlx_array_free(rn_w);
                if (dtype != .float32) {
                    const wb_f32 = try opZeros(s, &.{ rs.l, rs.n }, .float32);
                    defer _ = mlx.mlx_array_free(wb_f32);
                    const wnw_f32 = try opZeros(s, &.{rs.n}, .float32);
                    defer _ = mlx.mlx_array_free(wnw_f32);
                    const rn_wf = try loraUpAddRmsNorm(s, wb, wm, wbw, 0.5, .sushi, wnw_f32, 1e-6, dtype);
                    _ = mlx.mlx_array_free(rn_wf);
                    const rn_wt = try loraUpAddRmsNorm(s, wb_f32, wm, wbw, 0.5, .trainer, wnw_dt, 1e-6, dtype);
                    _ = mlx.mlx_array_free(rn_wt);
                    const rn_wtf = try loraUpAddRmsNorm(s, wb_f32, wm, wbw, 0.5, .trainer, wnw_f32, 1e-6, dtype);
                    _ = mlx.mlx_array_free(rn_wtf);
                }
            }
        }
        // Fused LoRA + HC stream expand (Opt #4b) for hc = 2, 4.
        for ([_]c_int{ 2, 4 }) |ehc| {
            const ex_x = try opZeros(s, &.{ l_dec, ehc, d }, dtype);
            defer _ = mlx.mlx_array_free(ex_x);
            const ex_post = try opZeros(s, &.{ l_dec, ehc }, .float32);
            defer _ = mlx.mlx_array_free(ex_post);
            const ex_comb = try opZeros(s, &.{ l_dec, ehc, ehc }, .float32);
            defer _ = mlx.mlx_array_free(ex_comb);
            const ex_base = try opZeros(s, &.{ l_dec, d }, dtype);
            defer _ = mlx.mlx_array_free(ex_base);
            const ex: HcExpand = .{ .x = ex_x, .post = ex_post, .comb = ex_comb };
            const eo = try loraAddExpand(s, ex_base, ex_base, .{ .a_t = la2, .b = eb2, .scale = 0.5, .round = .sushi }, ex);
            _ = mlx.mlx_array_free(eo);
            if (dtype != .float32) {
                const ex_base_f32 = try opZeros(s, &.{ l_dec, d }, .float32);
                defer _ = mlx.mlx_array_free(ex_base_f32);
                const eo_tr = try loraAddExpand(s, ex_base_f32, ex_base, .{ .a_t = la2, .b = eb2, .scale = 0.5, .round = .trainer, .out_dtype = dtype }, ex);
                _ = mlx.mlx_array_free(eo_tr);
            }
        }
        // In-place warm on genuinely sole-owned buffers (never aliasing xd/xd2/xd_g).
        const ip2: A = blk: {
            const tmp = try makeF32(s, buf_x[0 .. l_dec * hc * d], &.{ l_dec * hc, d });
            if (dtype == .float32) break :blk tmp;
            defer _ = mlx.mlx_array_free(tmp);
            break :blk try opAstype(s, tmp, dtype);
        };
        defer _ = mlx.mlx_array_free(ip2);
        const o_ip = try loraAddInto(s, ip2, xd2, .{ .a_t = la2, .b = eb2, .scale = 0.5, .round = .sushi });
        _ = mlx.mlx_array_free(o_ip);

        const ip3: A = blk: {
            const tmp = try makeF32(s, buf_x[0 .. l_dec * hc * d], &.{ l_dec, hc, d });
            if (dtype == .float32) break :blk tmp;
            defer _ = mlx.mlx_array_free(tmp);
            break :blk try opAstype(s, tmp, dtype);
        };
        defer _ = mlx.mlx_array_free(ip3);
        const c_ip = try crossMixInto(s, ip3, xd, .{ .a_t = la2, .b = eb2, .one_plus_dk = g_f32, .gamma = g_f32, .norm_w = w_f32 });
        _ = mlx.mlx_array_free(c_ip);
    }
}
