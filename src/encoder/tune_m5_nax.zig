//! Fused Metal 4 NAX tensor-core kernels for Mistral 5 (`bento tune-mistral5`).
//!
//! Zero DRAM materialization of unpacked FP32 weights (eliminates `m5_pair_unpack` /
//! `m5_unpack` 13x DRAM traffic and 3x re-unpack per checkpointed step):
//! 1. On-the-fly PAIR1 W16 STQ decode (all even rates 24..64 including Nano 24..48 &
//!    Flash 34, 38, 42, 46, 52) + Metal 4 NAX `16x32x16` BF16->FP32 GEMM (`pair1Fwd`,
//!    `pair1BwdX`, `pair1BwdScales`, `pair1Gemm`, `pair1RaggedGemm`).
//! 2. On-the-fly FAST6-G1 decode (EBCH12 + 2 KiB signed BF16 LUT) + Metal 4 NAX
//!    `16x32x16` BF16->FP32 GEMM (`fast6Fwd`, `fast6BwdX`, `fast6BwdScales`,
//!    `fast6GemmFwd`, `fast6GemmBwdX`).
//! 3. Pure command-buffer-appending API (`pass: metal.Pass`, zero implicit commit/wait)
//!    with runtime `hasNax(ctx)` gate.
const std = @import("std");
const metal_ctx = @import("metal_ctx.zig");
const metal = metal_ctx.metal;
const fmt = @import("sushi_exl3").format;
const m5_ops = @import("tune_m5_ops.zig");

pub const Bound = metal.Bound;

pub const TileMapEntry = extern struct {
    slot: u32,
    row_off: u32,
};

pub const Pair1Spec = struct {
    k: u32,
    n: u32,
    rate: u32,
    mult: u32,
    rot: u32,
    mask0: u32,
    mask1: u32,
    scale: f32,

    pub fn init(k: usize, n: usize, rate: u32) !Pair1Spec {
        if (k == 0 or n == 0 or k % 128 != 0 or n % 128 != 0) return error.InvalidShape;
        const row = fmt.pair1Pair(.{ .n = rate }) orelse return error.InvalidRate;
        return .{
            .k = @intCast(k),
            .n = @intCast(n),
            .rate = rate,
            .mult = row.mult,
            .rot = row.rot,
            .mask0 = row.mask0,
            .mask1 = row.mask1,
            .scale = @floatFromInt(row.scale),
        };
    }

    pub fn wordsPerExpert(self: Pair1Spec) usize {
        return (@as(usize, self.k) / 16) * (@as(usize, self.n) / 16) * self.rate;
    }
};

pub const Fast6Spec = struct {
    k: u32,
    n: u32,
    k_words: u32,

    pub fn init(k: usize, n: usize) !Fast6Spec {
        if (k == 0 or n == 0 or k % 128 != 0) return error.InvalidShape;
        return .{
            .k = @intCast(k),
            .n = @intCast(n),
            .k_words = @intCast(m5_ops.Fast6.wordsForK(k)),
        };
    }
};

const Pair1Params = extern struct {
    m: u32 = 0,
    k: u32 = 0,
    n: u32 = 0,
    it: u32 = 0,
    ot: u32 = 0,
    n_hw: u32 = 0,
    mult: u32 = 0,
    rot: u32 = 0,
    mask0: u32 = 0,
    mask1: u32 = 0,
    scale: f32 = 4096.0,
    num_tiles: u32 = 0,
    add: u32 = 0,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
    _pad2: u32 = 0,
};

const Fast6Params = extern struct {
    m: u32 = 0,
    k: u32 = 0,
    n: u32 = 0,
    k_words: u32 = 0,
    use_scales: u32 = 0,
    add: u32 = 0,
    _pad0: u32 = 0,
    _pad1: u32 = 0,
};

const AuxParams = extern struct {
    m: u32 = 0,
    d: u32 = 0,
    use_sm64: u32 = 0,
    round_bf: u32 = 0,
    save_raw: u32 = 0,
    add: u32 = 0,
    use_scales: u32 = 0,
    _pad: u32 = 0,
};

const prefix = "tune_m5_nax";

const entries = [_][:0]const u8{
    "m5_nax_h128_pre_bf16",
    "m5_nax_h128_post_f32",
    "m5_nax_scale_bf16",
    "m5_nax_reduce_scales",
    "m5_nax_zero_f32",
    "m5_nax_pair1_gemm_fwd",
    "m5_nax_pair1_gemm_bwd",
    "m5_nax_pair1_ragged_64_fwd",
    "m5_nax_pair1_ragged_64_bwd",
    "m5_nax_pair1_ragged_32_fwd",
    "m5_nax_pair1_ragged_32_bwd",
    "m5_nax_fast6_fwd",
    "m5_nax_fast6_bwd_scales",
    "m5_nax_fast6_bwd_dx",
};

fn divCeil(a: usize, b: usize) usize {
    return (a + b - 1) / b;
}

/// Returns true when the Metal device supports Apple10 NAX + Metal 4.
pub fn hasNax(ctx: *metal_ctx.Ctx) bool {
    return ctx.dev.supportsNax();
}

pub const available = hasNax;

/// Compiles and caches all Metal 4 NAX kernels on `ctx` (idempotent).
pub fn ensureCompiled(ctx: *metal_ctx.Ctx) (metal.Error || error{OutOfMemory})!void {
    if (!ctx.dev.supportsNax()) return error.MetalUnavailable;
    try ctx.compileEntriesVersion(prefix, msl_source, &entries, false, true);
}

fn getPipe(ctx: *metal_ctx.Ctx, comptime name: [:0]const u8) !metal.Pipeline {
    const key = prefix ++ ":" ++ name;
    return ctx.getCached(key) orelse blk: {
        try ensureCompiled(ctx);
        break :blk ctx.getCached(key) orelse return error.MetalCompile;
    };
}

/// Chooses the ragged M-tile height (`32` or `64`) given the maximum rows per expert.
pub fn chooseRaggedBm(max_rows: usize) u32 {
    return if (max_rows <= 32) 32 else 64;
}

/// Computes the exact number of compact `TileMapEntry` items for `seg_starts` at tile height `bm`.
pub fn raggedTileMapLen(seg_starts: []const u32, bm: u32) usize {
    if (seg_starts.len < 2) return 0;
    var total: usize = 0;
    for (0..seg_starts.len - 1) |slot| {
        const cnt = seg_starts[slot + 1] - seg_starts[slot];
        if (cnt > 0) total += (cnt + bm - 1) / bm;
    }
    return total;
}

/// Fills `out` with compact `{ slot, row_off }` entries covering only non-empty experts and rows.
pub fn fillRaggedTileMap(seg_starts: []const u32, bm: u32, out: []TileMapEntry) usize {
    if (seg_starts.len < 2) return 0;
    var idx: usize = 0;
    for (0..seg_starts.len - 1) |slot| {
        const cnt = seg_starts[slot + 1] - seg_starts[slot];
        var off: u32 = 0;
        while (off < cnt) : (off += bm) {
            out[idx] = .{ .slot = @intCast(slot), .row_off = off };
            idx += 1;
        }
    }
    return idx;
}

/// Allocates and builds the compact ragged tile map for `seg_starts` at tile height `bm`.
pub fn buildRaggedTileMap(allocator: std.mem.Allocator, seg_starts: []const u32, bm: u32) ![]TileMapEntry {
    const n = raggedTileMapLen(seg_starts, bm);
    const out = try allocator.alloc(TileMapEntry, n);
    _ = fillRaggedTileMap(seg_starts, bm, out);
    return out;
}

pub const Pair1FwdScratch = struct {
    a_bf16_bytes: usize,
    b_f32_bytes: usize,
};

pub fn pair1FwdScratchBytes(m: usize, k: usize, n: usize) Pair1FwdScratch {
    return .{
        .a_bf16_bytes = @max(m * k * 2, 16),
        .b_f32_bytes = @max(m * n * 4, 16),
    };
}

pub const Pair1BwdScratch = struct {
    db_bf16_bytes: usize,
    da_f32_bytes: usize,
};

pub fn pair1BwdScratchBytes(m: usize, k: usize, n: usize) Pair1BwdScratch {
    return .{
        .db_bf16_bytes = @max(m * n * 2, 16),
        .da_f32_bytes = @max(m * k * 4, 16),
    };
}

pub fn fast6FwdScratchBytes(m: usize, k: usize) usize {
    return @max(m * k * 2, 16);
}

pub const Fast6BwdXScratch = struct {
    dy_bf16_bytes: usize,
    dx_rot_f32_bytes: usize,
};

pub fn fast6BwdXScratchBytes(m: usize, k: usize, n: usize) Fast6BwdXScratch {
    return .{
        .dy_bf16_bytes = @max(m * n * 2, 16),
        .dx_rot_f32_bytes = @max(m * k * 4, 16),
    };
}

// ── Auxiliary H128 / Scale / Reduce Encoders (Command-Buffer-Appending) ──

/// Encodes `y_bf16 = bfloat(H128(x_f32 * signs))` (`signs == null` uses FAST6 SplitMix64 signs).
pub fn encodeH128PreBf16(
    ctx: *metal_ctx.Ctx,
    pass: metal.Pass,
    x_f32: Bound,
    signs_f16: ?Bound,
    y_bf16: Bound,
    m: usize,
    d: usize,
) !void {
    if (m == 0 or d == 0) return;
    if (d % 128 != 0) return error.InvalidShape;
    const pipe = try getPipe(ctx, "m5_nax_h128_pre_bf16");
    const p = AuxParams{
        .m = @intCast(m),
        .d = @intCast(d),
        .use_sm64 = @intFromBool(signs_f16 == null),
    };
    const s = signs_f16 orelse x_f32;
    const total_blks = m * (d / 128);
    pass.pipeline(pipe);
    pass.buffer(x_f32.buffer, x_f32.offset, 0);
    pass.buffer(s.buffer, s.offset, 1);
    pass.buffer(y_bf16.buffer, y_bf16.offset, 2);
    pass.constant(p, 3);
    pass.dispatchGroups(.{ .x = divCeil(total_blks, 4) }, .{ .x = 128 });
}

/// Encodes `raw = H128(x_f32); y (+)= bf(raw * signs, round_bf)` (`signs == null` uses SplitMix64).
pub fn encodeH128PostF32(
    ctx: *metal_ctx.Ctx,
    pass: metal.Pass,
    x_f32: Bound,
    signs_f16: ?Bound,
    y_f32: Bound,
    raw_out: ?Bound,
    m: usize,
    d: usize,
    round_bf: bool,
    add: bool,
) !void {
    if (m == 0 or d == 0) return;
    if (d % 128 != 0) return error.InvalidShape;
    const pipe = try getPipe(ctx, "m5_nax_h128_post_f32");
    const p = AuxParams{
        .m = @intCast(m),
        .d = @intCast(d),
        .use_sm64 = @intFromBool(signs_f16 == null),
        .round_bf = @intFromBool(round_bf),
        .save_raw = @intFromBool(raw_out != null),
        .add = @intFromBool(add),
    };
    const s = signs_f16 orelse x_f32;
    const r = raw_out orelse y_f32;
    const total_blks = m * (d / 128);
    pass.pipeline(pipe);
    pass.buffer(x_f32.buffer, x_f32.offset, 0);
    pass.buffer(s.buffer, s.offset, 1);
    pass.buffer(y_f32.buffer, y_f32.offset, 2);
    pass.buffer(r.buffer, r.offset, 3);
    pass.constant(p, 4);
    pass.dispatchGroups(.{ .x = divCeil(total_blks, 4) }, .{ .x = 128 });
}

/// Encodes `y_bf16[r, c] = bfloat(x_f32[r, c] * scales[c])` (`scales == null` casts directly).
pub fn encodeScaleBf16(
    ctx: *metal_ctx.Ctx,
    pass: metal.Pass,
    x_f32: Bound,
    scales_f32: ?Bound,
    y_bf16: Bound,
    m: usize,
    n: usize,
) !void {
    if (m == 0 or n == 0) return;
    const pipe = try getPipe(ctx, "m5_nax_scale_bf16");
    const p = AuxParams{
        .m = @intCast(m),
        .d = @intCast(n),
        .use_scales = @intFromBool(scales_f32 != null),
    };
    const s = scales_f32 orelse x_f32;
    pass.pipeline(pipe);
    pass.buffer(x_f32.buffer, x_f32.offset, 0);
    pass.buffer(s.buffer, s.offset, 1);
    pass.buffer(y_bf16.buffer, y_bf16.offset, 2);
    pass.constant(p, 3);
    pass.dispatchGroups(.{ .x = divCeil(m * n, 128) }, .{ .x = 128 });
}

/// Encodes GPU-reduced dot product along M: `out[c] (+)= sum_{r=0..m-1} a[r, c] * b[r, c]`.
pub fn encodeReduceScales(
    ctx: *metal_ctx.Ctx,
    pass: metal.Pass,
    a_f32: Bound,
    b_f32: Bound,
    out_f32: Bound,
    m: usize,
    d: usize,
    add: bool,
) !void {
    if (m == 0 or d == 0) return;
    const pipe = try getPipe(ctx, "m5_nax_reduce_scales");
    const p = AuxParams{
        .m = @intCast(m),
        .d = @intCast(d),
        .add = @intFromBool(add),
    };
    pass.pipeline(pipe);
    pass.buffer(a_f32.buffer, a_f32.offset, 0);
    pass.buffer(b_f32.buffer, b_f32.offset, 1);
    pass.buffer(out_f32.buffer, out_f32.offset, 2);
    pass.constant(p, 3);
    pass.dispatchGroups(.{ .x = divCeil(d, 32) }, .{ .x = 128 });
}

fn encodeZeroF32(ctx: *metal_ctx.Ctx, pass: metal.Pass, buf: Bound, len: usize) !void {
    if (len == 0) return;
    const pipe = try getPipe(ctx, "m5_nax_zero_f32");
    const n: u32 = @intCast(len);
    pass.pipeline(pipe);
    pass.buffer(buf.buffer, buf.offset, 0);
    pass.constant(n, 1);
    pass.dispatchGroups(.{ .x = divCeil(len, 128) }, .{ .x = 128 });
}

// ── PAIR1 Fused On-The-Fly NAX API ──

/// Inner PAIR1 NAX GEMM (zero DRAM weight unpack):
/// - `nt == false`: `y[m, n] (+)= a_bf16[m, k] @ W_inner[k, n]`
/// - `nt == true`:  `y[m, k] (+)= a_bf16[m, n] @ W_inner[k, n]^T`
pub fn pair1Gemm(
    ctx: *metal_ctx.Ctx,
    pass: metal.Pass,
    spec: Pair1Spec,
    m: usize,
    a_bf16: Bound,
    trellis_pm: Bound,
    y_f32: Bound,
    nt: bool,
    add: bool,
) !void {
    if (m == 0) return;
    const k_red: usize = if (nt) spec.n else spec.k;
    const n_out: usize = if (nt) spec.k else spec.n;
    const pipe = if (nt) try getPipe(ctx, "m5_nax_pair1_gemm_bwd") else try getPipe(ctx, "m5_nax_pair1_gemm_fwd");
    const p = Pair1Params{
        .m = @intCast(m),
        .k = @intCast(k_red),
        .n = @intCast(n_out),
        .it = spec.k / 16,
        .ot = spec.n / 16,
        .n_hw = spec.rate,
        .mult = spec.mult,
        .rot = spec.rot,
        .mask0 = spec.mask0,
        .mask1 = spec.mask1,
        .scale = spec.scale,
        .add = @intFromBool(add),
    };
    pass.pipeline(pipe);
    pass.buffer(a_bf16.buffer, a_bf16.offset, 0);
    pass.buffer(trellis_pm.buffer, trellis_pm.offset, 1);
    pass.buffer(y_f32.buffer, y_f32.offset, 2);
    pass.constant(p, 3);
    pass.dispatchGroups(.{
        .x = divCeil(n_out, 64),
        .y = divCeil(m, 64),
        .z = 1,
    }, .{ .x = 128 });
}

/// Ragged multi-expert PAIR1 NAX GEMM over ALL active experts in one launch (zero DRAM weight unpack).
pub fn pair1RaggedGemm(
    ctx: *metal_ctx.Ctx,
    pass: metal.Pass,
    spec: Pair1Spec,
    a_bf16: Bound,
    trellis_pm: Bound,
    expert_ids: Bound,
    seg_starts: Bound,
    tile_map: Bound,
    y_f32: Bound,
    num_m_tiles: usize,
    bm: u32,
    nt: bool,
    add: bool,
) !void {
    if (num_m_tiles == 0) return;
    if (bm != 32 and bm != 64) return error.InvalidShape;
    const k_red: usize = if (nt) spec.n else spec.k;
    const n_out: usize = if (nt) spec.k else spec.n;
    const pipe = if (bm == 32)
        (if (nt) try getPipe(ctx, "m5_nax_pair1_ragged_32_bwd") else try getPipe(ctx, "m5_nax_pair1_ragged_32_fwd"))
    else
        (if (nt) try getPipe(ctx, "m5_nax_pair1_ragged_64_bwd") else try getPipe(ctx, "m5_nax_pair1_ragged_64_fwd"));
    const p = Pair1Params{
        .k = @intCast(k_red),
        .n = @intCast(n_out),
        .it = spec.k / 16,
        .ot = spec.n / 16,
        .n_hw = spec.rate,
        .mult = spec.mult,
        .rot = spec.rot,
        .mask0 = spec.mask0,
        .mask1 = spec.mask1,
        .scale = spec.scale,
        .num_tiles = @intCast(num_m_tiles),
        .add = @intFromBool(add),
    };
    pass.pipeline(pipe);
    pass.buffer(a_bf16.buffer, a_bf16.offset, 0);
    pass.buffer(trellis_pm.buffer, trellis_pm.offset, 1);
    pass.buffer(expert_ids.buffer, expert_ids.offset, 2);
    pass.buffer(seg_starts.buffer, seg_starts.offset, 3);
    pass.buffer(tile_map.buffer, tile_map.offset, 4);
    pass.buffer(y_f32.buffer, y_f32.offset, 5);
    pass.constant(p, 6);
    pass.dispatchGroups(.{
        .x = divCeil(n_out, 64),
        .y = num_m_tiles,
        .z = 1,
    }, .{ .x = 128 });
}

/// Full PAIR1 forward: `Y = bf?(H128(H128(X * suh) @ W_inner) * svh)`.
/// Optionally writes `raw_out = H128(H128(X * suh) @ W_inner)` for `pair1BwdScales`.
pub fn pair1Fwd(
    ctx: *metal_ctx.Ctx,
    pass: metal.Pass,
    spec: Pair1Spec,
    m: usize,
    x: Bound,
    trellis_pm: Bound,
    suh: Bound,
    svh: Bound,
    y: Bound,
    raw_out: ?Bound,
    scratch_a: Bound,
    scratch_b: Bound,
    round_bf: bool,
) !void {
    if (m == 0) return;
    try encodeH128PreBf16(ctx, pass, x, suh, scratch_a, m, spec.k);
    pass.memoryBarrier();
    try pair1Gemm(ctx, pass, spec, m, scratch_a, trellis_pm, scratch_b, false, false);
    pass.memoryBarrier();
    try encodeH128PostF32(ctx, pass, scratch_b, svh, y, raw_out, m, spec.n, round_bf, false);
}

/// Full PAIR1 backward `dX`: `dX (+)= H128(H128(dY * svh) @ W_inner^T) * suh`.
/// Optionally writes `raw_in = H128(H128(dY * svh) @ W_inner^T)` for `pair1BwdScales`.
pub fn pair1BwdX(
    ctx: *metal_ctx.Ctx,
    pass: metal.Pass,
    spec: Pair1Spec,
    m: usize,
    dy: Bound,
    trellis_pm: Bound,
    suh: Bound,
    svh: Bound,
    dx: Bound,
    raw_in: ?Bound,
    scratch_db: Bound,
    scratch_da: Bound,
    add: bool,
) !void {
    if (m == 0) return;
    try encodeH128PreBf16(ctx, pass, dy, svh, scratch_db, m, spec.n);
    pass.memoryBarrier();
    try pair1Gemm(ctx, pass, spec, m, scratch_db, trellis_pm, scratch_da, true, false);
    pass.memoryBarrier();
    try encodeH128PostF32(ctx, pass, scratch_da, suh, dx, raw_in, m, spec.k, false, add);
}

/// GPU-reduced PAIR1 scale gradients (zero CPU copy):
/// - `d_suh[k] (+)= sum_m x[m, k] * raw_in[m, k]` (when `d_suh != null`)
/// - `d_svh[n] (+)= sum_m dy[m, n] * raw_out[m, n]` (when `d_svh != null`)
pub fn pair1BwdScales(
    ctx: *metal_ctx.Ctx,
    pass: metal.Pass,
    spec: Pair1Spec,
    m: usize,
    x: ?Bound,
    raw_in: ?Bound,
    d_suh: ?Bound,
    dy: ?Bound,
    raw_out: ?Bound,
    d_svh: ?Bound,
    add: bool,
) !void {
    if (m == 0) return;
    if (d_suh) |du| {
        const xb = x orelse return error.InvalidShape;
        const ri = raw_in orelse return error.InvalidShape;
        try encodeReduceScales(ctx, pass, xb, ri, du, m, spec.k, add);
    }
    if (d_svh) |dv| {
        const dyb = dy orelse return error.InvalidShape;
        const ro = raw_out orelse return error.InvalidShape;
        try encodeReduceScales(ctx, pass, dyb, ro, dv, m, spec.n, add);
    }
}

// ── FAST6-G1 Fused On-The-Fly NAX API ──

/// Inner FAST6-G1 NAX forward GEMM (zero DRAM weight unpack):
/// `y[m, n] (+)= (x_rot_bf16[m, k] @ Q[n, k]^T) * (scales[n] or 1)`.
pub fn fast6GemmFwd(
    ctx: *metal_ctx.Ctx,
    pass: metal.Pass,
    spec: Fast6Spec,
    m: usize,
    x_rot_bf16: Bound,
    words: Bound,
    scales: ?Bound,
    y: Bound,
    add: bool,
) !void {
    if (m == 0) return;
    const pipe = try getPipe(ctx, "m5_nax_fast6_fwd");
    const p = Fast6Params{
        .m = @intCast(m),
        .k = spec.k,
        .n = spec.n,
        .k_words = spec.k_words,
        .use_scales = @intFromBool(scales != null),
        .add = @intFromBool(add),
    };
    const sc = scales orelse y;
    pass.pipeline(pipe);
    pass.buffer(x_rot_bf16.buffer, x_rot_bf16.offset, 0);
    pass.buffer(words.buffer, words.offset, 1);
    pass.buffer(sc.buffer, sc.offset, 2);
    pass.buffer(y.buffer, y.offset, 3);
    pass.constant(p, 4);
    pass.dispatchGroups(.{
        .x = divCeil(spec.n, 64),
        .y = divCeil(m, 64),
        .z = 1,
    }, .{ .x = 128 });
}

/// Full FAST6-G1 forward: `Y (+)= (H128(X * sm64) @ Q^T) * (scales or 1)`.
pub fn fast6Fwd(
    ctx: *metal_ctx.Ctx,
    pass: metal.Pass,
    spec: Fast6Spec,
    m: usize,
    x: Bound,
    words: Bound,
    scales: ?Bound,
    y: Bound,
    scratch_x: Bound,
    add: bool,
) !void {
    if (m == 0) return;
    try encodeH128PreBf16(ctx, pass, x, null, scratch_x, m, spec.k);
    pass.memoryBarrier();
    try fast6GemmFwd(ctx, pass, spec, m, scratch_x, words, scales, y, add);
}

/// Inner FAST6-G1 NAX backward `dX_rot` GEMM (zero DRAM weight unpack):
/// `dx_rot[m, k] (+)= dy_scaled_bf16[m, n] @ Q[n, k]`.
pub fn fast6GemmBwdX(
    ctx: *metal_ctx.Ctx,
    pass: metal.Pass,
    spec: Fast6Spec,
    m: usize,
    dy_scaled_bf16: Bound,
    words: Bound,
    dx_rot: Bound,
    add: bool,
) !void {
    if (m == 0) return;
    const pipe = try getPipe(ctx, "m5_nax_fast6_bwd_dx");
    const p = Fast6Params{
        .m = @intCast(m),
        .k = spec.k,
        .n = spec.n,
        .k_words = spec.k_words,
        .add = @intFromBool(add),
    };
    pass.pipeline(pipe);
    pass.buffer(dy_scaled_bf16.buffer, dy_scaled_bf16.offset, 0);
    pass.buffer(words.buffer, words.offset, 1);
    pass.buffer(dx_rot.buffer, dx_rot.offset, 2);
    pass.constant(p, 3);
    pass.dispatchGroups(.{
        .x = divCeil(spec.k, 64),
        .y = divCeil(m, 64),
        .z = 1,
    }, .{ .x = 128 });
}

/// Full FAST6-G1 backward `dX`: `dX (+)= H128((dY * scales) @ Q) * sm64`.
pub fn fast6BwdX(
    ctx: *metal_ctx.Ctx,
    pass: metal.Pass,
    spec: Fast6Spec,
    m: usize,
    dy: Bound,
    words: Bound,
    scales: ?Bound,
    dx: Bound,
    scratch_dy: Bound,
    scratch_dx: Bound,
    add: bool,
) !void {
    if (m == 0) return;
    try encodeScaleBf16(ctx, pass, dy, scales, scratch_dy, m, spec.n);
    pass.memoryBarrier();
    try fast6GemmBwdX(ctx, pass, spec, m, scratch_dy, words, scratch_dx, false);
    pass.memoryBarrier();
    try encodeH128PostF32(ctx, pass, scratch_dx, null, dx, null, m, spec.k, false, add);
}

/// Fused FAST6-G1 backward `dScales` (zero `[M, N]` intermediate DRAM buffer, GPU-reduced):
/// `d_scales[n] (+)= sum_m dY[m, n] * (H128(X * sm64) @ Q^T)[m, n]`.
pub fn fast6BwdScales(
    ctx: *metal_ctx.Ctx,
    pass: metal.Pass,
    spec: Fast6Spec,
    m: usize,
    x: Bound,
    dy: Bound,
    words: Bound,
    d_scales: Bound,
    scratch_x: Bound,
    add: bool,
) !void {
    if (m == 0) return;
    if (!add) try encodeZeroF32(ctx, pass, d_scales, spec.n);
    try encodeH128PreBf16(ctx, pass, x, null, scratch_x, m, spec.k);
    pass.memoryBarrier();
    const pipe = try getPipe(ctx, "m5_nax_fast6_bwd_scales");
    const p = Fast6Params{
        .m = @intCast(m),
        .k = spec.k,
        .n = spec.n,
        .k_words = spec.k_words,
        .add = @intFromBool(add),
    };
    pass.pipeline(pipe);
    pass.buffer(scratch_x.buffer, scratch_x.offset, 0);
    pass.buffer(words.buffer, words.offset, 1);
    pass.buffer(dy.buffer, dy.offset, 2);
    pass.buffer(d_scales.buffer, d_scales.offset, 3);
    pass.constant(p, 4);
    pass.dispatchGroups(.{
        .x = divCeil(spec.n, 64),
        .y = divCeil(m, 64),
        .z = 1,
    }, .{ .x = 128 });
}

// ── Comptime FAST6-G1 Table Generation (Exact Match to fast6_g1_tables.zig) ──

const fast6_magnitudes = [_]u8{
    1,  1,  1,  2,  3,  3,  4,  5,  5,  6,  7,  8,  8,   9,   10,  11,
    12, 12, 13, 14, 15, 16, 17, 17, 18, 19, 20, 21, 22,  23,  24,  24,
    25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37,  38,  39,  40,
    41, 42, 43, 44, 46, 47, 48, 50, 51, 53, 55, 58, 60,  64,  68,  76,
    1,  1,  2,  2,  3,  4,  5,  5,  6,  7,  8,  9,  10,  11,  12,  13,
    14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26,  27,  28,  29,
    30, 31, 32, 33, 34, 36, 37, 38, 39, 40, 41, 42, 44,  45,  46,  47,
    49, 50, 51, 53, 54, 56, 57, 59, 61, 63, 66, 68, 72,  76,  81,  90,
    1,  1,  2,  3,  4,  5,  6,  7,  8,  9,  10, 11, 12,  13,  14,  15,
    16, 17, 19, 20, 21, 22, 23, 25, 26, 27, 28, 29, 31,  32,  33,  35,
    36, 37, 38, 40, 41, 42, 44, 45, 46, 48, 49, 50, 52,  53,  55,  56,
    58, 59, 61, 63, 65, 66, 68, 70, 73, 75, 78, 81, 85,  90,  96,  107,
    1,  1,  2,  3,  4,  5,  7,  8,  9,  10, 11, 13, 14,  15,  17,  18,
    19, 21, 22, 24, 25, 26, 28, 29, 31, 32, 34, 35, 37,  38,  40,  41,
    43, 44, 46, 47, 49, 50, 52, 54, 55, 57, 58, 60, 62,  63,  65,  67,
    69, 71, 73, 75, 77, 79, 81, 84, 87, 90, 93, 97, 101, 107, 115, 127,
};

fn buildFast6BookMsl() []const u8 {
    @setEvalBranchQuota(500_000);
    var buf: [2048 * 6]u8 = undefined;
    var pos: usize = 0;
    for (0..16) |m_lo| {
        const tbl = m_lo & 3;
        const shift: u3 = @intCast((m_lo >> 2) & 3);
        for (0..128) |entry| {
            const p = (entry >> 6) & 1;
            const lo = (entry >> 4) & 3;
            const hi = entry & 15;
            const idx = 64 * tbl + 2 * (hi + 16 * (lo & 1)) + (p ^ (lo >> 1));
            const mag: i32 = @intCast(fast6_magnitudes[idx] >> shift);
            const val: i32 = if (lo >= 2) -mag else mag;
            const s = std.fmt.bufPrint(buf[pos..], "{d},", .{val}) catch unreachable;
            pos += s.len;
        }
    }
    const final = buf[0..pos].*;
    return &final;
}

const msl_fast6_book_decl: []const u8 =
    "constant bfloat FAST6_G1_BOOK_BF16[2048] = {" ++ buildFast6BookMsl() ++ "};\n";

pub const msl_source: [:0]const u8 =
    \\#include <metal_stdlib>
    \\#include <metal_tensor>
    \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    \\using namespace metal;
    \\using namespace mpp::tensor_ops;
    \\#define M5_UNROLL _Pragma("clang loop unroll(full)")
    \\
    \\struct Pair1Params {
    \\    uint m, k, n, it;
    \\    uint ot, n_hw, mult, rot;
    \\    uint mask0, mask1;
    \\    float scale;
    \\    uint num_tiles, add, _pad0, _pad1, _pad2;
    \\};
    \\
    \\struct TileMapEntry {
    \\    uint slot;
    \\    uint row_off;
    \\};
    \\
    \\struct Fast6Params {
    \\    uint m, k, n, k_words;
    \\    uint use_scales, add, _pad0, _pad1;
    \\};
    \\
    \\struct AuxParams {
    \\    uint m, d, use_sm64, round_bf;
    \\    uint save_raw, add, use_scales, _pad;
    \\};
    \\
    \\constant ushort4 FAST6_G1_EBCH128_Q_U16[8] = {
    \\    ushort4(0x96AAu, 0x5AF0u, 0x0CC0u, 0x6060u),
    \\    ushort4(0x96AAu, 0x69C3u, 0x0C3Fu, 0x3A3Au),
    \\    ushort4(0xA566u, 0x5500u, 0x6556u, 0xF906u),
    \\    ushort4(0xA566u, 0x99CCu, 0x65A9u, 0xA35Cu),
    \\    ushort4(0xAA96u, 0x96C3u, 0x596Au, 0x6F6Fu),
    \\    ushort4(0x5569u, 0xA5F0u, 0x5995u, 0xCACAu),
    \\    ushort4(0x995Au, 0x9933u, 0xCF03u, 0x09F6u),
    \\    ushort4(0x66A5u, 0x55FFu, 0xCFFCu, 0xAC53u),
    \\};
    \\
++ msl_fast6_book_decl ++
    \\__attribute__((always_inline)) static inline uint2 nax_origin(uint lane) {
    \\    const uint qid = lane >> 2u;
    \\    return uint2(((qid & 2u) | (lane & 1u)) << 2u, (qid & 4u) | ((lane >> 1u) & 3u));
    \\}
    \\
    \\template<typename D>
    \\__attribute__((always_inline)) static inline void nax_zero(thread D& d) {
    \\    M5_UNROLL for (uint s = 0u; s < 16u; ++s) d[s] = 0.0f;
    \\}
    \\
    \\__attribute__((always_inline)) static inline float sm64_sign_f32(uint k) {
    \\    ulong z = ulong(k) + 0x9E3779B97F4A7C15ul;
    \\    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ul;
    \\    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBul;
    \\    return ((z ^ (z >> 31u)) & 1ul) ? -1.0f : 1.0f;
    \\}
    \\
    \\__attribute__((always_inline)) static inline float bf_round(float x, uint on) {
    \\    uint b = as_type<uint>(x);
    \\    return on && isfinite(x) ? as_type<float>((b + 0x7fffu + ((b >> 16u) & 1u)) & 0xffff0000u) : x;
    \\}
    \\
    \\__attribute__((always_inline)) static inline float4 fwht128_f32(float4 v, uint lane) {
    \\    const float a = v.x + v.y, b = v.x - v.y, c = v.z + v.w, d = v.z - v.w;
    \\    v = float4(a + c, b + d, a - c, b - d);
    \\    M5_UNROLL for (ushort bit = 1u; bit <= 16u; bit *= 2u) {
    \\        const float4 p = simd_shuffle_xor(v, bit);
    \\        v = (lane & bit) ? (p - v) : (v + p);
    \\    }
    \\    return v * 0.08838834764831845f;
    \\}
    \\
    \\__attribute__((always_inline)) static inline uint fast6_g1_ebch12_sub16_mask(uint code12, uint sub16) {
    \\    const uint f7 = code12 & 127u;
    \\    const uint inv = (code12 >> 7u) & 1u;
    \\    const uint inv_eff = inv ^ (popcount((f7 >> 4u) & sub16) & 1u);
    \\    uint m = (0u - inv_eff) & 0xFFFFu;
    \\    m ^= (0u - ((f7 >> 0u) & 1u)) & 0xAAAAu;
    \\    m ^= (0u - ((f7 >> 1u) & 1u)) & 0xCCCCu;
    \\    m ^= (0u - ((f7 >> 2u) & 1u)) & 0xF0F0u;
    \\    m ^= (0u - ((f7 >> 3u) & 1u)) & 0xFF00u;
    \\    const uint c = code12 >> 8u;
    \\    const ushort4 q = FAST6_G1_EBCH128_Q_U16[sub16];
    \\    m ^= (0u - ((c >> 0u) & 1u)) & uint(q[0]);
    \\    m ^= (0u - ((c >> 1u) & 1u)) & uint(q[1]);
    \\    m ^= (0u - ((c >> 2u) & 1u)) & uint(q[2]);
    \\    m ^= (0u - ((c >> 3u) & 1u)) & uint(q[3]);
    \\    return m;
    \\}
    \\
    \\__attribute__((always_inline)) static inline vec<bfloat, 4> fast6_g1_decode4_bf16(
    \\    const constant bfloat* row, ushort q16, uchar l8, uint pm4)
    \\{
    \\    const uint i0 = ((pm4 & 1u) << 6u) | ((uint(l8) &   3u) << 4u) | ( q16         & 15u);
    \\    const uint i1 = ((pm4 & 2u) << 5u) | ((uint(l8) &  12u) << 2u) | ((q16 >>  4u) & 15u);
    \\    const uint i2 = ((pm4 & 4u) << 4u) | ( uint(l8) &  48u       ) | ((q16 >>  8u) & 15u);
    \\    const uint i3 = ((pm4 & 8u) << 3u) | ((uint(l8) & 192u) >> 2u) | ((q16 >> 12u) & 15u);
    \\    return vec<bfloat, 4>(row[i0], row[i1], row[i2], row[i3]);
    \\}
    \\
    \\template<typename D>
    \\__attribute__((always_inline)) static inline void nax_store_16x32(
    \\    const thread D& acc,
    \\    device float* y,
    \\    ulong y_stride,
    \\    uint r0,
    \\    uint c0,
    \\    uint m_lim,
    \\    uint n_lim,
    \\    uint2 org,
    \\    bool add,
    \\    device const float* scales,
    \\    bool use_scales)
    \\{
    \\    const uint ry0 = r0 + org.y;
    \\    const uint ry1 = ry0 + 8u;
    \\    const bool v0 = ry0 < m_lim;
    \\    const bool v1 = ry1 < m_lim;
    \\    M5_UNROLL for (uint ct = 0u; ct < 2u; ++ct) {
    \\        const uint col = c0 + ct * 16u + org.x;
    \\        if (col + 4u <= n_lim) {
    \\            const float4 sc = use_scales ? *(const device float4*)(scales + col) : float4(1.0f);
    \\            if (v0) {
    \\                device float* dst = y + ulong(ry0) * y_stride + col;
    \\                float4 fv = float4(acc[ct * 8u], acc[ct * 8u + 1u], acc[ct * 8u + 2u], acc[ct * 8u + 3u]) * sc;
    \\                if ((y_stride & 3ul) == 0ul && ((reinterpret_cast<ulong>(dst) & 15ul) == 0ul)) {
    \\                    if (add) *(device float4*)dst += fv; else *(device float4*)dst = fv;
    \\                } else {
    \\                    if (add) { dst[0] += fv.x; dst[1] += fv.y; dst[2] += fv.z; dst[3] += fv.w; }
    \\                    else     { dst[0]  = fv.x; dst[1]  = fv.y; dst[2]  = fv.z; dst[3]  = fv.w; }
    \\                }
    \\            }
    \\            if (v1) {
    \\                device float* dst = y + ulong(ry1) * y_stride + col;
    \\                float4 fv = float4(acc[ct * 8u + 4u], acc[ct * 8u + 5u], acc[ct * 8u + 6u], acc[ct * 8u + 7u]) * sc;
    \\                if ((y_stride & 3ul) == 0ul && ((reinterpret_cast<ulong>(dst) & 15ul) == 0ul)) {
    \\                    if (add) *(device float4*)dst += fv; else *(device float4*)dst = fv;
    \\                } else {
    \\                    if (add) { dst[0] += fv.x; dst[1] += fv.y; dst[2] += fv.z; dst[3] += fv.w; }
    \\                    else     { dst[0]  = fv.x; dst[1]  = fv.y; dst[2]  = fv.z; dst[3]  = fv.w; }
    \\                }
    \\            }
    \\        } else if (col < n_lim) {
    \\            const uint tail = n_lim - col;
    \\            if (v0) {
    \\                device float* dst = y + ulong(ry0) * y_stride + col;
    \\                for (uint j = 0u; j < tail; ++j) {
    \\                    const float sc = use_scales ? scales[col + j] : 1.0f;
    \\                    const float v = acc[ct * 8u + j] * sc;
    \\                    dst[j] = add ? (dst[j] + v) : v;
    \\                }
    \\            }
    \\            if (v1) {
    \\                device float* dst = y + ulong(ry1) * y_stride + col;
    \\                for (uint j = 0u; j < tail; ++j) {
    \\                    const float sc = use_scales ? scales[col + j] : 1.0f;
    \\                    const float v = acc[ct * 8u + 4u + j] * sc;
    \\                    dst[j] = add ? (dst[j] + v) : v;
    \\                }
    \\            }
    \\        }
    \\    }
    \\}
    \\
    \\// ─────────────────────────────────────────────────────────────────────────────
    \\// 1. Auxiliary H128 Rotate, Scale-Cast, Reduce, Zero Kernels
    \\// ─────────────────────────────────────────────────────────────────────────────
    \\
    \\kernel void m5_nax_h128_pre_bf16(
    \\    device const float* x [[buffer(0)]],
    \\    device const half* signs [[buffer(1)]],
    \\    device bfloat* y [[buffer(2)]],
    \\    constant AuxParams& p [[buffer(3)]],
    \\    uint tg_x [[threadgroup_position_in_grid]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]])
    \\{
    \\    const uint blks_per_row = p.d >> 7u;
    \\    const uint blk = tg_x * 4u + sg;
    \\    if (blk >= p.m * blks_per_row) return;
    \\    const uint row = blk / blks_per_row;
    \\    const uint col = (blk % blks_per_row) * 128u + lane * 4u;
    \\    const ulong idx = ulong(row) * p.d + col;
    \\    float4 s;
    \\    if (p.use_sm64 != 0u) {
    \\        s = float4(sm64_sign_f32(col), sm64_sign_f32(col + 1u), sm64_sign_f32(col + 2u), sm64_sign_f32(col + 3u));
    \\    } else {
    \\        s = float4(*(const device half4*)(signs + col));
    \\    }
    \\    float4 v = *(const device float4*)(x + idx) * s;
    \\    v = fwht128_f32(v, lane);
    \\    *(device vec<bfloat, 4>*)(y + idx) = vec<bfloat, 4>(bfloat(v.x), bfloat(v.y), bfloat(v.z), bfloat(v.w));
    \\}
    \\
    \\kernel void m5_nax_h128_post_f32(
    \\    device const float* x [[buffer(0)]],
    \\    device const half* signs [[buffer(1)]],
    \\    device float* y [[buffer(2)]],
    \\    device float* raw_out [[buffer(3)]],
    \\    constant AuxParams& p [[buffer(4)]],
    \\    uint tg_x [[threadgroup_position_in_grid]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]])
    \\{
    \\    const uint blks_per_row = p.d >> 7u;
    \\    const uint blk = tg_x * 4u + sg;
    \\    if (blk >= p.m * blks_per_row) return;
    \\    const uint row = blk / blks_per_row;
    \\    const uint col = (blk % blks_per_row) * 128u + lane * 4u;
    \\    const ulong idx = ulong(row) * p.d + col;
    \\    float4 v = fwht128_f32(*(const device float4*)(x + idx), lane);
    \\    if (p.save_raw != 0u) *(device float4*)(raw_out + idx) = v;
    \\    float4 s;
    \\    if (p.use_sm64 != 0u) {
    \\        s = float4(sm64_sign_f32(col), sm64_sign_f32(col + 1u), sm64_sign_f32(col + 2u), sm64_sign_f32(col + 3u));
    \\    } else {
    \\        s = float4(*(const device half4*)(signs + col));
    \\    }
    \\    v *= s;
    \\    if (p.round_bf != 0u) {
    \\        v = float4(bf_round(v.x, 1u), bf_round(v.y, 1u), bf_round(v.z, 1u), bf_round(v.w, 1u));
    \\    }
    \\    if (p.add != 0u) *(device float4*)(y + idx) += v;
    \\    else *(device float4*)(y + idx) = v;
    \\}
    \\
    \\kernel void m5_nax_scale_bf16(
    \\    device const float* x [[buffer(0)]],
    \\    device const float* scales [[buffer(1)]],
    \\    device bfloat* y [[buffer(2)]],
    \\    constant AuxParams& p [[buffer(3)]],
    \\    uint id [[thread_position_in_grid]])
    \\{
    \\    const uint total = p.m * p.d;
    \\    if (id >= total) return;
    \\    const float sc = (p.use_scales != 0u) ? scales[id % p.d] : 1.0f;
    \\    y[id] = bfloat(x[id] * sc);
    \\}
    \\
    \\kernel void m5_nax_reduce_scales(
    \\    device const float* a [[buffer(0)]],
    \\    device const float* b [[buffer(1)]],
    \\    device float* out [[buffer(2)]],
    \\    constant AuxParams& p [[buffer(3)]],
    \\    uint tg_x [[threadgroup_position_in_grid]],
    \\    uint tid [[thread_index_in_threadgroup]])
    \\{
    \\    const uint col_local = tid & 31u;
    \\    const uint r_lane = tid >> 5u; // 0..3
    \\    const uint col = tg_x * 32u + col_local;
    \\    float acc = 0.0f;
    \\    if (col < p.d) {
    \\        for (uint r = r_lane; r < p.m; r += 4u) {
    \\            const ulong idx = ulong(r) * p.d + col;
    \\            acc = fma(a[idx], b[idx], acc);
    \\        }
    \\    }
    \\    threadgroup float smem[4][32];
    \\    smem[r_lane][col_local] = acc;
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    if (r_lane == 0u && col < p.d) {
    \\        const float total = smem[0][col_local] + smem[1][col_local] + smem[2][col_local] + smem[3][col_local];
    \\        if (p.add != 0u) out[col] += total; else out[col] = total;
    \\    }
    \\}
    \\
    \\kernel void m5_nax_zero_f32(
    \\    device float* y [[buffer(0)]],
    \\    constant uint& n [[buffer(1)]],
    \\    uint id [[thread_position_in_grid]])
    \\{
    \\    if (id < n) y[id] = 0.0f;
    \\}
    \\
    \\// ─────────────────────────────────────────────────────────────────────────────
    \\// 2. Fused On-The-Fly PAIR1 W16 STQ Decode + Metal 4 NAX BF16->FP32 GEMM
    \\// ─────────────────────────────────────────────────────────────────────────────
    \\
    \\template<bool NT>
    \\inline void pair1_decode_tile_swz(
    \\    device const uint* codes,
    \\    threadgroup bfloat* B_tg,
    \\    uint expert,
    \\    uint tk,
    \\    uint tn,
    \\    uint k_local_tile,
    \\    uint n_local_tile,
    \\    uint sub,
    \\    constant Pair1Params& p)
    \\{
    \\    const uint i_idx = NT ? tn : tk;
    \\    const uint o_idx = NT ? tk : tn;
    \\    const ulong tile_idx = ((ulong(expert) * (p.ot >> 1u) + (o_idx >> 1u)) * p.it + i_idx) * 2ul + (o_idx & 1u);
    \\    const uint words = p.n_hw >> 1u;
    \\    device const uint* tc = codes + tile_idx * words;
    \\    const half sc = half(p.scale);
    \\    const uint r0_sub = ((sub & 1u) << 3u) | ((sub & 12u) >> 1u);
    \\    const uint c_hi = (sub & 2u) << 2u;
    \\    const uint n_base = n_local_tile * 16u;
    \\    const uint k_base = k_local_tile * 16u;
    \\    M5_UNROLL for (uint g = 0u; g < 8u; ++g) {
    \\        const uint pair = (g << 4u) | sub;
    \\        const uint c = c_hi | g;
    \\        const uint end = ((pair + 1u) * p.n_hw) >> 3u;
    \\        const uint last = (end - 1u) >> 5u;
    \\        const ulong bits = (ulong(tc[last ? last - 1u : words - 1u]) << 32u) | tc[last];
    \\        const uint hash = uint(ushort(bits >> (32u * (last + 1u) - end))) * p.mult;
    \\        const half2 h0 = as_type<half2>(hash & p.mask0);
    \\        const half2 h1 = as_type<half2>(rotate(hash, p.rot) & p.mask1);
    \\        const bfloat w0 = bfloat(float((h0.x + h0.y) * sc));
    \\        const bfloat w1 = bfloat(float((h1.x + h1.y) * sc));
    \\        if constexpr (!NT) {
    \\            const uint row = n_base + c;
    \\            const uint swz = (row & 7u) << 2u;
    \\            const uint col = (k_base + r0_sub) ^ swz;
    \\            *(threadgroup vec<bfloat, 2>*)(B_tg + row * 32u + col) = vec<bfloat, 2>(w0, w1);
    \\        } else {
    \\            const uint row0 = n_base + r0_sub;
    \\            const uint row1 = row0 + 1u;
    \\            const uint kcol = k_base + c;
    \\            B_tg[row0 * 32u + (kcol ^ ((row0 & 7u) << 2u))] = w0;
    \\            B_tg[row1 * 32u + (kcol ^ ((row1 & 7u) << 2u))] = w1;
    \\        }
    \\    }
    \\}
    \\
    \\template<uint BM, bool NT>
    \\inline void pair1_nax_gemm_core(
    \\    device const bfloat* x_base,
    \\    device const uint* codes,
    \\    device float* y_base,
    \\    uint expert,
    \\    uint m_total,
    \\    uint row0,
    \\    uint col0,
    \\    ulong x_stride,
    \\    ulong y_stride,
    \\    uint tid,
    \\    uint sg,
    \\    uint lane,
    \\    constant Pair1Params& p,
    \\    threadgroup bfloat B_tg[2][64 * 32])
    \\{
    \\    const uint k_tiles = p.k >> 4u;
    \\    const uint n_tiles = p.n >> 4u;
    \\    const uint tn0 = col0 >> 4u;
    \\    const uint2 org = nax_origin(lane);
    \\    const uint sg_m = sg >> 1u;
    \\    const uint sg_n = sg & 1u;
    \\    const uint my_c0 = col0 + sg_n * 32u;
    \\    const uint my_r0 = row0 + sg_m * (BM >> 1u);
    \\
    \\    constexpr auto desc = matmul2d_descriptor(
    \\        16, 32, 16, false, true, true,
    \\        matmul2d_descriptor::mode::multiply_accumulate);
    \\    matmul2d<desc, execution_simdgroup> op;
    \\    auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    \\    auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    \\    auto acc0 = op.template get_destination_cooperative_tensor<
    \\        metal::remove_addrspace_t<decltype(left)>,
    \\        metal::remove_addrspace_t<decltype(right)>, float>();
    \\    auto acc1 = op.template get_destination_cooperative_tensor<
    \\        metal::remove_addrspace_t<decltype(left)>,
    \\        metal::remove_addrspace_t<decltype(right)>, float>();
    \\    nax_zero(acc0);
    \\    if constexpr (BM == 64u) nax_zero(acc1);
    \\
    \\    const uint tile_idx = tid >> 4u;
    \\    const uint sub = tid & 15u;
    \\    const uint t_n = tile_idx & 3u;
    \\    const uint t_k = tile_idx >> 2u;
    \\    const bool n_in = (tn0 + t_n) < n_tiles;
    \\
    \\    const uint last_m = m_total - 1u;
    \\    const device bfloat* xp0 = x_base + ulong(min(my_r0 + org.y, last_m)) * x_stride + org.x;
    \\    const device bfloat* xp1 = x_base + ulong(min(my_r0 + org.y + 8u, last_m)) * x_stride + org.x;
    \\    const device bfloat* xp2 = (BM == 64u) ? (x_base + ulong(min(my_r0 + 16u + org.y, last_m)) * x_stride + org.x) : xp0;
    \\    const device bfloat* xp3 = (BM == 64u) ? (x_base + ulong(min(my_r0 + 16u + org.y + 8u, last_m)) * x_stride + org.x) : xp1;
    \\
    \\    const uint b_r0 = sg_n * 32u + org.y;
    \\    const uint b_r1 = b_r0 + 8u;
    \\    const uint b_r2 = b_r0 + 16u;
    \\    const uint b_r3 = b_r0 + 24u;
    \\    const uint swz = (org.y & 7u) << 2u;
    \\
    \\    uint buf = 0u;
    \\    for (uint tk0 = 0u; tk0 < k_tiles; tk0 += 2u) {
    \\        threadgroup bfloat* bcur = B_tg[buf];
    \\        if (n_in && (tk0 + t_k < k_tiles)) {
    \\            pair1_decode_tile_swz<NT>(codes, bcur, expert, tk0 + t_k, tn0 + t_n, t_k, t_n, sub, p);
    \\        } else {
    \\            const uint nb = t_n * 16u;
    \\            const uint kb = t_k * 16u;
    \\            for (uint r = 0u; r < 16u; ++r) {
    \\                const uint row = nb + r;
    \\                bcur[row * 32u + ((kb + sub) ^ ((row & 7u) << 2u))] = bfloat(0.0f);
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        // Step 0: tk0
    \\        {
    \\            const uint col_s = org.x ^ swz;
    \\            const vec<bfloat, 4> r0 = *(const threadgroup vec<bfloat, 4>*)(bcur + b_r0 * 32u + col_s);
    \\            const vec<bfloat, 4> r1 = *(const threadgroup vec<bfloat, 4>*)(bcur + b_r1 * 32u + col_s);
    \\            const vec<bfloat, 4> r2 = *(const threadgroup vec<bfloat, 4>*)(bcur + b_r2 * 32u + col_s);
    \\            const vec<bfloat, 4> r3 = *(const threadgroup vec<bfloat, 4>*)(bcur + b_r3 * 32u + col_s);
    \\            M5_UNROLL for (uint c = 0u; c < 4u; ++c) {
    \\                right[c] = r0[c]; right[4u + c] = r1[c];
    \\                right[8u + c] = r2[c]; right[12u + c] = r3[c];
    \\            }
    \\            const uint k0 = tk0 << 4u;
    \\            const vec<bfloat, 4> a0 = *(const device vec<bfloat, 4>*)(xp0 + k0);
    \\            const vec<bfloat, 4> a1 = *(const device vec<bfloat, 4>*)(xp1 + k0);
    \\            M5_UNROLL for (uint c = 0u; c < 4u; ++c) { left[c] = a0[c]; left[4u + c] = a1[c]; }
    \\            op.run(left, right, acc0);
    \\            if constexpr (BM == 64u) {
    \\                const vec<bfloat, 4> a2 = *(const device vec<bfloat, 4>*)(xp2 + k0);
    \\                const vec<bfloat, 4> a3 = *(const device vec<bfloat, 4>*)(xp3 + k0);
    \\                M5_UNROLL for (uint c = 0u; c < 4u; ++c) { left[c] = a2[c]; left[4u + c] = a3[c]; }
    \\                op.run(left, right, acc1);
    \\            }
    \\        }
    \\        // Step 1: tk0 + 1
    \\        if (tk0 + 1u < k_tiles) {
    \\            const uint col_s = (16u + org.x) ^ swz;
    \\            const vec<bfloat, 4> r0 = *(const threadgroup vec<bfloat, 4>*)(bcur + b_r0 * 32u + col_s);
    \\            const vec<bfloat, 4> r1 = *(const threadgroup vec<bfloat, 4>*)(bcur + b_r1 * 32u + col_s);
    \\            const vec<bfloat, 4> r2 = *(const threadgroup vec<bfloat, 4>*)(bcur + b_r2 * 32u + col_s);
    \\            const vec<bfloat, 4> r3 = *(const threadgroup vec<bfloat, 4>*)(bcur + b_r3 * 32u + col_s);
    \\            M5_UNROLL for (uint c = 0u; c < 4u; ++c) {
    \\                right[c] = r0[c]; right[4u + c] = r1[c];
    \\                right[8u + c] = r2[c]; right[12u + c] = r3[c];
    \\            }
    \\            const uint k1 = (tk0 + 1u) << 4u;
    \\            const vec<bfloat, 4> a0 = *(const device vec<bfloat, 4>*)(xp0 + k1);
    \\            const vec<bfloat, 4> a1 = *(const device vec<bfloat, 4>*)(xp1 + k1);
    \\            M5_UNROLL for (uint c = 0u; c < 4u; ++c) { left[c] = a0[c]; left[4u + c] = a1[c]; }
    \\            op.run(left, right, acc0);
    \\            if constexpr (BM == 64u) {
    \\                const vec<bfloat, 4> a2 = *(const device vec<bfloat, 4>*)(xp2 + k1);
    \\                const vec<bfloat, 4> a3 = *(const device vec<bfloat, 4>*)(xp3 + k1);
    \\                M5_UNROLL for (uint c = 0u; c < 4u; ++c) { left[c] = a2[c]; left[4u + c] = a3[c]; }
    \\                op.run(left, right, acc1);
    \\            }
    \\        }
    \\        buf ^= 1u;
    \\    }
    \\
    \\    const bool add = p.add != 0u;
    \\    nax_store_16x32(acc0, y_base, y_stride, my_r0, my_c0, m_total, p.n, org, add, nullptr, false);
    \\    if constexpr (BM == 64u) {
    \\        nax_store_16x32(acc1, y_base, y_stride, my_r0 + 16u, my_c0, m_total, p.n, org, add, nullptr, false);
    \\    }
    \\}
    \\
    \\#define P1_LIN_ARGS \
    \\    device const bfloat* x [[buffer(0)]], device const uint* codes [[buffer(1)]], device float* y [[buffer(2)]], \
    \\    constant Pair1Params& p [[buffer(3)]], uint3 tg_pos [[threadgroup_position_in_grid]], \
    \\    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
    \\
    \\kernel void m5_nax_pair1_gemm_fwd(P1_LIN_ARGS) {
    \\    const uint row0 = tg_pos.y * 64u, col0 = tg_pos.x * 64u;
    \\    if (row0 >= p.m || col0 >= p.n) return;
    \\    threadgroup bfloat B_tg[2][64 * 32];
    \\    pair1_nax_gemm_core<64, false>(x, codes, y, 0u, p.m, row0, col0, ulong(p.k), ulong(p.n), tid, sg, lane, p, B_tg);
    \\}
    \\
    \\kernel void m5_nax_pair1_gemm_bwd(P1_LIN_ARGS) {
    \\    const uint row0 = tg_pos.y * 64u, col0 = tg_pos.x * 64u;
    \\    if (row0 >= p.m || col0 >= p.n) return;
    \\    threadgroup bfloat B_tg[2][64 * 32];
    \\    pair1_nax_gemm_core<64, true>(x, codes, y, 0u, p.m, row0, col0, ulong(p.k), ulong(p.n), tid, sg, lane, p, B_tg);
    \\}
    \\
    \\#define P1_RAG_ARGS \
    \\    device const bfloat* x [[buffer(0)]], device const uint* codes [[buffer(1)]], \
    \\    device const uint* expert_ids [[buffer(2)]], device const uint* seg_starts [[buffer(3)]], \
    \\    device const TileMapEntry* tile_map [[buffer(4)]], device float* y [[buffer(5)]], \
    \\    constant Pair1Params& p [[buffer(6)]], uint3 tg_pos [[threadgroup_position_in_grid]], \
    \\    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
    \\
    \\template<uint BM, bool NT>
    \\inline void run_pair1_ragged(
    \\    device const bfloat* x, device const uint* codes,
    \\    device const uint* expert_ids, device const uint* seg_starts,
    \\    device const TileMapEntry* tile_map, device float* y,
    \\    constant Pair1Params& p, uint3 tg_pos, uint tid, uint sg, uint lane,
    \\    threadgroup bfloat B_tg[2][64 * 32])
    \\{
    \\    if (tg_pos.y >= p.num_tiles) return;
    \\    const TileMapEntry tm = tile_map[tg_pos.y];
    \\    const uint start = seg_starts[tm.slot];
    \\    const uint cnt = seg_starts[tm.slot + 1u] - start;
    \\    const uint col0 = tg_pos.x * 64u;
    \\    if (tm.row_off >= cnt || col0 >= p.n) return;
    \\    const uint eid = expert_ids[tm.slot];
    \\    pair1_nax_gemm_core<BM, NT>(
    \\        x + ulong(start) * p.k, codes, y + ulong(start) * p.n,
    \\        eid, cnt, tm.row_off, col0, ulong(p.k), ulong(p.n),
    \\        tid, sg, lane, p, B_tg);
    \\}
    \\
    \\kernel void m5_nax_pair1_ragged_64_fwd(P1_RAG_ARGS) { threadgroup bfloat B_tg[2][64 * 32]; run_pair1_ragged<64, false>(x, codes, expert_ids, seg_starts, tile_map, y, p, tg_pos, tid, sg, lane, B_tg); }
    \\kernel void m5_nax_pair1_ragged_64_bwd(P1_RAG_ARGS) { threadgroup bfloat B_tg[2][64 * 32]; run_pair1_ragged<64, true>(x, codes, expert_ids, seg_starts, tile_map, y, p, tg_pos, tid, sg, lane, B_tg); }
    \\kernel void m5_nax_pair1_ragged_32_fwd(P1_RAG_ARGS) { threadgroup bfloat B_tg[2][64 * 32]; run_pair1_ragged<32, false>(x, codes, expert_ids, seg_starts, tile_map, y, p, tg_pos, tid, sg, lane, B_tg); }
    \\kernel void m5_nax_pair1_ragged_32_bwd(P1_RAG_ARGS) { threadgroup bfloat B_tg[2][64 * 32]; run_pair1_ragged<32, true>(x, codes, expert_ids, seg_starts, tile_map, y, p, tg_pos, tid, sg, lane, B_tg); }
    \\
    \\// ─────────────────────────────────────────────────────────────────────────────
    \\// 3. Fused On-The-Fly FAST6-G1 Decode + Metal 4 NAX BF16->FP32 Forward & BwdScales
    \\// ─────────────────────────────────────────────────────────────────────────────
    \\
    \\template<bool BWD_SCALES>
    \\inline void fast6_fwd_core(
    \\    device const bfloat* x,
    \\    device const uint* words,
    \\    device const float* aux, // scales (fwd) or dy (bwd_scales)
    \\    device float* out,       // y (fwd) or d_scales (bwd_scales)
    \\    constant Fast6Params& p,
    \\    uint3 tg_pos,
    \\    uint tid,
    \\    uint sg,
    \\    uint lane,
    \\    threadgroup bfloat B_tg[2][64 * 32])
    \\{
    \\    const uint row0 = tg_pos.y * 64u;
    \\    const uint col0 = tg_pos.x * 64u;
    \\    if (row0 >= p.m || col0 >= p.n) return;
    \\
    \\    const uint G = p.k >> 7u;
    \\    const uint2 org = nax_origin(lane);
    \\    const uint sg_m = sg >> 1u;
    \\    const uint sg_n = sg & 1u;
    \\    const uint my_c0 = col0 + sg_n * 32u;
    \\    const uint my_r0 = row0 + sg_m * 32u;
    \\
    \\    constexpr auto desc = matmul2d_descriptor(
    \\        16, 32, 16, false, true, true,
    \\        matmul2d_descriptor::mode::multiply_accumulate);
    \\    matmul2d<desc, execution_simdgroup> op;
    \\    auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    \\    auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    \\    auto acc0 = op.template get_destination_cooperative_tensor<
    \\        metal::remove_addrspace_t<decltype(left)>,
    \\        metal::remove_addrspace_t<decltype(right)>, float>();
    \\    auto acc1 = op.template get_destination_cooperative_tensor<
    \\        metal::remove_addrspace_t<decltype(left)>,
    \\        metal::remove_addrspace_t<decltype(right)>, float>();
    \\    nax_zero(acc0);
    \\    nax_zero(acc1);
    \\
    \\    const uint w_row = tid >> 1u;     // 0..63
    \\    const uint k_half = tid & 1u;     // 0..1 (16 weights each -> 32 K-cols)
    \\    const uint n_idx = col0 + w_row;
    \\    const bool n_ok = n_idx < p.n;
    \\    const device uint* w_row_ptr = words + ulong(n_ok ? n_idx : 0u) * p.k_words;
    \\    const device ushort* meta_ptr = (const device ushort*)(w_row_ptr + ulong(G) * 24ul);
    \\    const uint w_swz = (w_row & 7u) << 2u;
    \\
    \\    const uint last_m = p.m - 1u;
    \\    const device bfloat* xp0 = x + ulong(min(my_r0 + org.y, last_m)) * p.k + org.x;
    \\    const device bfloat* xp1 = x + ulong(min(my_r0 + org.y + 8u, last_m)) * p.k + org.x;
    \\    const device bfloat* xp2 = x + ulong(min(my_r0 + 16u + org.y, last_m)) * p.k + org.x;
    \\    const device bfloat* xp3 = x + ulong(min(my_r0 + 16u + org.y + 8u, last_m)) * p.k + org.x;
    \\
    \\    const uint b_r0 = sg_n * 32u + org.y;
    \\    const uint b_r1 = b_r0 + 8u;
    \\    const uint b_r2 = b_r0 + 16u;
    \\    const uint b_r3 = b_r0 + 24u;
    \\    const uint swz = (org.y & 7u) << 2u;
    \\
    \\    for (uint g = 0u; g < G; ++g) {
    \\        const uint meta_u16 = n_ok ? uint(meta_ptr[g]) : 0u;
    \\        const constant bfloat* row_lut = FAST6_G1_BOOK_BF16 + ((meta_u16 & 15u) << 7u);
    \\        const device uint* blk = w_row_ptr + ulong(g) * 24ul;
    \\        for (uint t = 0u; t < 4u; ++t) {
    \\            threadgroup bfloat* bcur = B_tg[t & 1u];
    \\            const uint sub16 = (t << 1u) | k_half;
    \\            const uint k_base = k_half * 16u;
    \\            if (n_ok) {
    \\                const uint mask16 = fast6_g1_ebch12_sub16_mask(meta_u16 >> 4u, sub16);
    \\                const uint2 h2 = ((const device uint2*)blk)[sub16];
    \\                const uint l4 = blk[16u + sub16];
    \\                const vec<bfloat, 4> q0 = fast6_g1_decode4_bf16(row_lut, ushort(h2.x & 0xFFFFu), uchar( l4         & 0xFFu),  mask16         & 15u);
    \\                const vec<bfloat, 4> q1 = fast6_g1_decode4_bf16(row_lut, ushort(h2.x >> 16u),    uchar((l4 >>  8u) & 0xFFu), (mask16 >>  4u) & 15u);
    \\                const vec<bfloat, 4> q2 = fast6_g1_decode4_bf16(row_lut, ushort(h2.y & 0xFFFFu), uchar((l4 >> 16u) & 0xFFu), (mask16 >>  8u) & 15u);
    \\                const vec<bfloat, 4> q3 = fast6_g1_decode4_bf16(row_lut, ushort(h2.y >> 16u),    uchar((l4 >> 24u) & 0xFFu), (mask16 >> 12u) & 15u);
    \\                *(threadgroup vec<bfloat, 4>*)(bcur + w_row * 32u + ((k_base +  0u) ^ w_swz)) = q0;
    \\                *(threadgroup vec<bfloat, 4>*)(bcur + w_row * 32u + ((k_base +  4u) ^ w_swz)) = q1;
    \\                *(threadgroup vec<bfloat, 4>*)(bcur + w_row * 32u + ((k_base +  8u) ^ w_swz)) = q2;
    \\                *(threadgroup vec<bfloat, 4>*)(bcur + w_row * 32u + ((k_base + 12u) ^ w_swz)) = q3;
    \\            } else {
    \\                const vec<bfloat, 4> z = vec<bfloat, 4>(bfloat(0.0f));
    \\                *(threadgroup vec<bfloat, 4>*)(bcur + w_row * 32u + ((k_base +  0u) ^ w_swz)) = z;
    \\                *(threadgroup vec<bfloat, 4>*)(bcur + w_row * 32u + ((k_base +  4u) ^ w_swz)) = z;
    \\                *(threadgroup vec<bfloat, 4>*)(bcur + w_row * 32u + ((k_base +  8u) ^ w_swz)) = z;
    \\                *(threadgroup vec<bfloat, 4>*)(bcur + w_row * 32u + ((k_base + 12u) ^ w_swz)) = z;
    \\            }
    \\            threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\            const uint k_off0 = g * 128u + t * 32u;
    \\            // Step 0: k_sub = 0
    \\            {
    \\                const uint col_s = org.x ^ swz;
    \\                const vec<bfloat, 4> r0 = *(const threadgroup vec<bfloat, 4>*)(bcur + b_r0 * 32u + col_s);
    \\                const vec<bfloat, 4> r1 = *(const threadgroup vec<bfloat, 4>*)(bcur + b_r1 * 32u + col_s);
    \\                const vec<bfloat, 4> r2 = *(const threadgroup vec<bfloat, 4>*)(bcur + b_r2 * 32u + col_s);
    \\                const vec<bfloat, 4> r3 = *(const threadgroup vec<bfloat, 4>*)(bcur + b_r3 * 32u + col_s);
    \\                M5_UNROLL for (uint c = 0u; c < 4u; ++c) {
    \\                    right[c] = r0[c]; right[4u + c] = r1[c];
    \\                    right[8u + c] = r2[c]; right[12u + c] = r3[c];
    \\                }
    \\                const vec<bfloat, 4> a0 = *(const device vec<bfloat, 4>*)(xp0 + k_off0);
    \\                const vec<bfloat, 4> a1 = *(const device vec<bfloat, 4>*)(xp1 + k_off0);
    \\                M5_UNROLL for (uint c = 0u; c < 4u; ++c) { left[c] = a0[c]; left[4u + c] = a1[c]; }
    \\                op.run(left, right, acc0);
    \\                const vec<bfloat, 4> a2 = *(const device vec<bfloat, 4>*)(xp2 + k_off0);
    \\                const vec<bfloat, 4> a3 = *(const device vec<bfloat, 4>*)(xp3 + k_off0);
    \\                M5_UNROLL for (uint c = 0u; c < 4u; ++c) { left[c] = a2[c]; left[4u + c] = a3[c]; }
    \\                op.run(left, right, acc1);
    \\            }
    \\            // Step 1: k_sub = 1
    \\            {
    \\                const uint col_s = (16u + org.x) ^ swz;
    \\                const vec<bfloat, 4> r0 = *(const threadgroup vec<bfloat, 4>*)(bcur + b_r0 * 32u + col_s);
    \\                const vec<bfloat, 4> r1 = *(const threadgroup vec<bfloat, 4>*)(bcur + b_r1 * 32u + col_s);
    \\                const vec<bfloat, 4> r2 = *(const threadgroup vec<bfloat, 4>*)(bcur + b_r2 * 32u + col_s);
    \\                const vec<bfloat, 4> r3 = *(const threadgroup vec<bfloat, 4>*)(bcur + b_r3 * 32u + col_s);
    \\                M5_UNROLL for (uint c = 0u; c < 4u; ++c) {
    \\                    right[c] = r0[c]; right[4u + c] = r1[c];
    \\                    right[8u + c] = r2[c]; right[12u + c] = r3[c];
    \\                }
    \\                const uint k_off1 = k_off0 + 16u;
    \\                const vec<bfloat, 4> a0 = *(const device vec<bfloat, 4>*)(xp0 + k_off1);
    \\                const vec<bfloat, 4> a1 = *(const device vec<bfloat, 4>*)(xp1 + k_off1);
    \\                M5_UNROLL for (uint c = 0u; c < 4u; ++c) { left[c] = a0[c]; left[4u + c] = a1[c]; }
    \\                op.run(left, right, acc0);
    \\                const vec<bfloat, 4> a2 = *(const device vec<bfloat, 4>*)(xp2 + k_off1);
    \\                const vec<bfloat, 4> a3 = *(const device vec<bfloat, 4>*)(xp3 + k_off1);
    \\                M5_UNROLL for (uint c = 0u; c < 4u; ++c) { left[c] = a2[c]; left[4u + c] = a3[c]; }
    \\                op.run(left, right, acc1);
    \\            }
    \\        }
    \\    }
    \\
    \\    if constexpr (!BWD_SCALES) {
    \\        const bool add = p.add != 0u;
    \\        const bool use_sc = p.use_scales != 0u;
    \\        nax_store_16x32(acc0, out, ulong(p.n), my_r0, my_c0, p.m, p.n, org, add, aux, use_sc);
    \\        nax_store_16x32(acc1, out, ulong(p.n), my_r0 + 16u, my_c0, p.m, p.n, org, add, aux, use_sc);
    \\    } else {
    \\        // Register-only reduction across 32 rows per SG -> atomic add to d_scales[col].
    \\        const uint ry0 = my_r0 + org.y;
    \\        const uint ry1 = ry0 + 8u;
    \\        const uint ry2 = my_r0 + 16u + org.y;
    \\        const uint ry3 = ry2 + 8u;
    \\        M5_UNROLL for (uint ct = 0u; ct < 2u; ++ct) {
    \\            const uint col = my_c0 + ct * 16u + org.x;
    \\            float4 sum = float4(0.0f);
    \\            if (col < p.n) {
    \\                const uint tail = min(4u, p.n - col);
    \\                if (ry0 < p.m) {
    \\                    const device float* dy = aux + ulong(ry0) * p.n + col;
    \\                    for (uint j = 0u; j < tail; ++j) sum[j] = fma(acc0[ct * 8u + j], dy[j], sum[j]);
    \\                }
    \\                if (ry1 < p.m) {
    \\                    const device float* dy = aux + ulong(ry1) * p.n + col;
    \\                    for (uint j = 0u; j < tail; ++j) sum[j] = fma(acc0[ct * 8u + 4u + j], dy[j], sum[j]);
    \\                }
    \\                if (ry2 < p.m) {
    \\                    const device float* dy = aux + ulong(ry2) * p.n + col;
    \\                    for (uint j = 0u; j < tail; ++j) sum[j] = fma(acc1[ct * 8u + j], dy[j], sum[j]);
    \\                }
    \\                if (ry3 < p.m) {
    \\                    const device float* dy = aux + ulong(ry3) * p.n + col;
    \\                    for (uint j = 0u; j < tail; ++j) sum[j] = fma(acc1[ct * 8u + 4u + j], dy[j], sum[j]);
    \\                }
    \\            }
    \\            // Lanes sharing the same org.x span org.y in 0..7 via xor {2, 4, 16}.
    \\            sum += simd_shuffle_xor(sum, 2);
    \\            sum += simd_shuffle_xor(sum, 4);
    \\            sum += simd_shuffle_xor(sum, 16);
    \\            if (org.y == 0u && col < p.n) {
    \\                const uint tail = min(4u, p.n - col);
    \\                for (uint j = 0u; j < tail; ++j) {
    \\                    atomic_fetch_add_explicit((device atomic_float*)(out + col + j), sum[j], memory_order_relaxed);
    \\                }
    \\            }
    \\        }
    \\    }
    \\}
    \\
    \\kernel void m5_nax_fast6_fwd(
    \\    device const bfloat* x [[buffer(0)]],
    \\    device const uint* words [[buffer(1)]],
    \\    device const float* scales [[buffer(2)]],
    \\    device float* y [[buffer(3)]],
    \\    constant Fast6Params& p [[buffer(4)]],
    \\    uint3 tg_pos [[threadgroup_position_in_grid]],
    \\    uint tid [[thread_index_in_threadgroup]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]])
    \\{
    \\    threadgroup bfloat B_tg[2][64 * 32];
    \\    fast6_fwd_core<false>(x, words, scales, y, p, tg_pos, tid, sg, lane, B_tg);
    \\}
    \\
    \\kernel void m5_nax_fast6_bwd_scales(
    \\    device const bfloat* x [[buffer(0)]],
    \\    device const uint* words [[buffer(1)]],
    \\    device const float* dy [[buffer(2)]],
    \\    device float* d_scales [[buffer(3)]],
    \\    constant Fast6Params& p [[buffer(4)]],
    \\    uint3 tg_pos [[threadgroup_position_in_grid]],
    \\    uint tid [[thread_index_in_threadgroup]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]])
    \\{
    \\    threadgroup bfloat B_tg[2][64 * 32];
    \\    fast6_fwd_core<true>(x, words, dy, d_scales, p, tg_pos, tid, sg, lane, B_tg);
    \\}
    \\
    \\// ─────────────────────────────────────────────────────────────────────────────
    \\// 4. Fused On-The-Fly FAST6-G1 Decode + Metal 4 NAX BF16->FP32 Backward dX
    \\//    dX_rot[M, K] (+)= dY_scaled_bf16[M, N] @ Q[N, K]  (transpose_right = false)
    \\// ─────────────────────────────────────────────────────────────────────────────
    \\
    \\kernel void m5_nax_fast6_bwd_dx(
    \\    device const bfloat* dy [[buffer(0)]],
    \\    device const uint* words [[buffer(1)]],
    \\    device float* dx_rot [[buffer(2)]],
    \\    constant Fast6Params& p [[buffer(3)]],
    \\    uint3 tg_pos [[threadgroup_position_in_grid]],
    \\    uint tid [[thread_index_in_threadgroup]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]])
    \\{
    \\    const uint row0 = tg_pos.y * 64u;
    \\    const uint col0 = tg_pos.x * 64u; // along K (multiple of 64; 1/2 of H128 block g)
    \\    if (row0 >= p.m || col0 >= p.k) return;
    \\
    \\    const uint G = p.k >> 7u;
    \\    const uint g = col0 >> 7u;
    \\    const uint half_g = (col0 >> 6u) & 1u; // 0 -> sub16 0..3, 1 -> sub16 4..7
    \\    const uint2 org = nax_origin(lane);
    \\    const uint sg_m = sg >> 1u;
    \\    const uint sg_n = sg & 1u;
    \\    const uint my_c0 = col0 + sg_n * 32u;
    \\    const uint my_r0 = row0 + sg_m * 32u;
    \\
    \\    constexpr auto desc = matmul2d_descriptor(
    \\        16, 32, 16, false, false, true,
    \\        matmul2d_descriptor::mode::multiply_accumulate);
    \\    matmul2d<desc, execution_simdgroup> op;
    \\    auto left = op.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    \\    auto right = op.template get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    \\    auto acc0 = op.template get_destination_cooperative_tensor<
    \\        metal::remove_addrspace_t<decltype(left)>,
    \\        metal::remove_addrspace_t<decltype(right)>, float>();
    \\    auto acc1 = op.template get_destination_cooperative_tensor<
    \\        metal::remove_addrspace_t<decltype(left)>,
    \\        metal::remove_addrspace_t<decltype(right)>, float>();
    \\    nax_zero(acc0);
    \\    nax_zero(acc1);
    \\
    \\    threadgroup bfloat B_tg[2][32 * 64]; // 8192 B double-buffered [BK=32, BN=64]
    \\
    \\    const uint w_row = tid >> 2u;       // 0..31 (N-rows in current BK=32 strip)
    \\    const uint sub_local = tid & 3u;    // 0..3 (16 K-cols each -> 64 K-cols)
    \\    const uint sub16 = (half_g << 2u) | sub_local;
    \\    const uint w_swz = (w_row & 7u) << 2u;
    \\    const uint k_base = sub_local * 16u;
    \\
    \\    const uint last_m = p.m - 1u;
    \\    const uint ry0 = min(my_r0 + org.y, last_m);
    \\    const uint ry1 = min(my_r0 + org.y + 8u, last_m);
    \\    const uint ry2 = min(my_r0 + 16u + org.y, last_m);
    \\    const uint ry3 = min(my_r0 + 16u + org.y + 8u, last_m);
    \\    const device bfloat* dy0 = dy + ulong(ry0) * p.n;
    \\    const device bfloat* dy1 = dy + ulong(ry1) * p.n;
    \\    const device bfloat* dy2 = dy + ulong(ry2) * p.n;
    \\    const device bfloat* dy3 = dy + ulong(ry3) * p.n;
    \\    const bool aligned_n = (p.n & 3u) == 0u;
    \\
    \\    const uint swz = (org.y & 7u) << 2u;
    \\    const uint c_off0 = (sg_n * 32u + org.x) ^ swz;
    \\    const uint c_off1 = (sg_n * 32u + 16u + org.x) ^ swz;
    \\
    \\    uint buf = 0u;
    \\    for (uint n0 = 0u; n0 < p.n; n0 += 32u) {
    \\        threadgroup bfloat* bcur = B_tg[buf];
    \\        const uint n_idx = n0 + w_row;
    \\        if (n_idx < p.n) {
    \\            const device uint* w_row_ptr = words + ulong(n_idx) * p.k_words;
    \\            const uint meta_u16 = uint(((const device ushort*)(w_row_ptr + ulong(G) * 24ul))[g]);
    \\            const constant bfloat* row_lut = FAST6_G1_BOOK_BF16 + ((meta_u16 & 15u) << 7u);
    \\            const device uint* blk = w_row_ptr + ulong(g) * 24ul;
    \\            const uint mask16 = fast6_g1_ebch12_sub16_mask(meta_u16 >> 4u, sub16);
    \\            const uint2 h2 = ((const device uint2*)blk)[sub16];
    \\            const uint l4 = blk[16u + sub16];
    \\            const vec<bfloat, 4> q0 = fast6_g1_decode4_bf16(row_lut, ushort(h2.x & 0xFFFFu), uchar( l4         & 0xFFu),  mask16         & 15u);
    \\            const vec<bfloat, 4> q1 = fast6_g1_decode4_bf16(row_lut, ushort(h2.x >> 16u),    uchar((l4 >>  8u) & 0xFFu), (mask16 >>  4u) & 15u);
    \\            const vec<bfloat, 4> q2 = fast6_g1_decode4_bf16(row_lut, ushort(h2.y & 0xFFFFu), uchar((l4 >> 16u) & 0xFFu), (mask16 >>  8u) & 15u);
    \\            const vec<bfloat, 4> q3 = fast6_g1_decode4_bf16(row_lut, ushort(h2.y >> 16u),    uchar((l4 >> 24u) & 0xFFu), (mask16 >> 12u) & 15u);
    \\            *(threadgroup vec<bfloat, 4>*)(bcur + w_row * 64u + ((k_base +  0u) ^ w_swz)) = q0;
    \\            *(threadgroup vec<bfloat, 4>*)(bcur + w_row * 64u + ((k_base +  4u) ^ w_swz)) = q1;
    \\            *(threadgroup vec<bfloat, 4>*)(bcur + w_row * 64u + ((k_base +  8u) ^ w_swz)) = q2;
    \\            *(threadgroup vec<bfloat, 4>*)(bcur + w_row * 64u + ((k_base + 12u) ^ w_swz)) = q3;
    \\        } else {
    \\            const vec<bfloat, 4> z = vec<bfloat, 4>(bfloat(0.0f));
    \\            *(threadgroup vec<bfloat, 4>*)(bcur + w_row * 64u + ((k_base +  0u) ^ w_swz)) = z;
    \\            *(threadgroup vec<bfloat, 4>*)(bcur + w_row * 64u + ((k_base +  4u) ^ w_swz)) = z;
    \\            *(threadgroup vec<bfloat, 4>*)(bcur + w_row * 64u + ((k_base +  8u) ^ w_swz)) = z;
    \\            *(threadgroup vec<bfloat, 4>*)(bcur + w_row * 64u + ((k_base + 12u) ^ w_swz)) = z;
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        const bool full_n = aligned_n && (n0 + 32u <= p.n);
    \\        M5_UNROLL for (uint k_sub = 0u; k_sub < 2u; ++k_sub) {
    \\            const uint n_off = n0 + k_sub * 16u;
    \\            if (n_off >= p.n) break;
    \\            const uint br0 = k_sub * 16u + org.y;
    \\            const uint br1 = br0 + 8u;
    \\            const vec<bfloat, 4> b0 = *(const threadgroup vec<bfloat, 4>*)(bcur + br0 * 64u + c_off0);
    \\            const vec<bfloat, 4> b1 = *(const threadgroup vec<bfloat, 4>*)(bcur + br1 * 64u + c_off0);
    \\            const vec<bfloat, 4> b2 = *(const threadgroup vec<bfloat, 4>*)(bcur + br0 * 64u + c_off1);
    \\            const vec<bfloat, 4> b3 = *(const threadgroup vec<bfloat, 4>*)(bcur + br1 * 64u + c_off1);
    \\            M5_UNROLL for (uint c = 0u; c < 4u; ++c) {
    \\                right[c] = b0[c]; right[4u + c] = b1[c];
    \\                right[8u + c] = b2[c]; right[12u + c] = b3[c];
    \\            }
    \\            if (full_n) {
    \\                const vec<bfloat, 4> a0 = *(const device vec<bfloat, 4>*)(dy0 + n_off + org.x);
    \\                const vec<bfloat, 4> a1 = *(const device vec<bfloat, 4>*)(dy1 + n_off + org.x);
    \\                M5_UNROLL for (uint c = 0u; c < 4u; ++c) { left[c] = a0[c]; left[4u + c] = a1[c]; }
    \\                op.run(left, right, acc0);
    \\                const vec<bfloat, 4> a2 = *(const device vec<bfloat, 4>*)(dy2 + n_off + org.x);
    \\                const vec<bfloat, 4> a3 = *(const device vec<bfloat, 4>*)(dy3 + n_off + org.x);
    \\                M5_UNROLL for (uint c = 0u; c < 4u; ++c) { left[c] = a2[c]; left[4u + c] = a3[c]; }
    \\                op.run(left, right, acc1);
    \\            } else {
    \\                M5_UNROLL for (uint c = 0u; c < 4u; ++c) {
    \\                    const uint nn = n_off + org.x + c;
    \\                    const bool vn = nn < p.n;
    \\                    left[c] = vn ? dy0[nn] : bfloat(0.0f);
    \\                    left[4u + c] = vn ? dy1[nn] : bfloat(0.0f);
    \\                }
    \\                op.run(left, right, acc0);
    \\                M5_UNROLL for (uint c = 0u; c < 4u; ++c) {
    \\                    const uint nn = n_off + org.x + c;
    \\                    const bool vn = nn < p.n;
    \\                    left[c] = vn ? dy2[nn] : bfloat(0.0f);
    \\                    left[4u + c] = vn ? dy3[nn] : bfloat(0.0f);
    \\                }
    \\                op.run(left, right, acc1);
    \\            }
    \\        }
    \\        buf ^= 1u;
    \\    }
    \\
    \\    nax_store_16x32(acc0, dx_rot, ulong(p.k), my_r0, my_c0, p.m, p.k, org, p.add != 0u, nullptr, false);
    \\    nax_store_16x32(acc1, dx_rot, ulong(p.k), my_r0 + 16u, my_c0, p.m, p.k, org, p.add != 0u, nullptr, false);
    \\}
;

// ── Numerical Parity Unit Tests & Microbenchmark ──

fn relL2(ref: []const f32, got: []const f32) f64 {
    var err_sq: f64 = 0;
    var ref_sq: f64 = 0;
    for (ref, got) |r, g| {
        const d = @as(f64, r) - @as(f64, g);
        err_sq += d * d;
        ref_sq += @as(f64, r) * @as(f64, r);
    }
    if (ref_sq == 0) return @sqrt(err_sq);
    return @sqrt(err_sq / ref_sq);
}

fn boundOf(e: metal_ctx.PoolEntry) Bound {
    return .{ .buffer = e.buf, .offset = 0 };
}

fn uploadSlice(e: metal_ctx.PoolEntry, data: anytype) void {
    const raw = std.mem.sliceAsBytes(data);
    @memcpy(e.buf.bytes()[0..raw.len], raw);
}

fn downloadSlice(e: metal_ctx.PoolEntry, dst: anytype) void {
    const raw = std.mem.sliceAsBytes(dst);
    @memcpy(raw, e.buf.bytes()[0..raw.len]);
}

test "tune_m5_nax: PAIR1 fwd/bwdX/bwdScales parity across Nano/Flash shapes & Flash rates" {
    try metal_ctx.requireGpu();
    var ctx = try metal_ctx.Ctx.init(std.testing.allocator);
    defer ctx.deinit();
    if (!hasNax(&ctx)) return error.SkipZigTest;

    const alloc = std.testing.allocator;
    const ref_ops = m5_ops.Ops{ .allocator = alloc, .ctx = &ctx };
    var rng = std.Random.DefaultPrng.init(0x5A17_0001);
    const rand = rng.random();

    const Case = struct { m: usize, k: usize, n: usize, rate: u32 };
    const cases = [_]Case{
        // Flash rates 34, 38, 42, 46, 52 + Nano/edge rates 24, 32, 48, 64
        .{ .m = 17, .k = 256, .n = 384, .rate = 24 },
        .{ .m = 64, .k = 768, .n = 512, .rate = 34 },
        .{ .m = 65, .k = 512, .n = 768, .rate = 38 },
        .{ .m = 33, .k = 768, .n = 1024, .rate = 42 },
        .{ .m = 128, .k = 512, .n = 512, .rate = 46 },
        .{ .m = 48, .k = 1536, .n = 768, .rate = 52 },
        .{ .m = 19, .k = 384, .n = 256, .rate = 64 },
    };

    for (cases) |tc| {
        const spec = try Pair1Spec.init(tc.k, tc.n, tc.rate);
        const trellis = try alloc.alloc(u16, spec.wordsPerExpert());
        defer alloc.free(trellis);
        rand.bytes(std.mem.sliceAsBytes(trellis));

        const suh = try alloc.alloc(f16, tc.k);
        defer alloc.free(suh);
        const svh = try alloc.alloc(f16, tc.n);
        defer alloc.free(svh);
        for (suh) |*v| v.* = @floatCast((rand.float(f32) - 0.5) * 2.0);
        for (svh) |*v| v.* = @floatCast((rand.float(f32) - 0.5) * 2.0);

        const x = try alloc.alloc(f32, tc.m * tc.k);
        defer alloc.free(x);
        const dy = try alloc.alloc(f32, tc.m * tc.n);
        defer alloc.free(dy);
        for (x) |*v| v.* = (rand.float(f32) - 0.5) * 2.0;
        for (dy) |*v| v.* = (rand.float(f32) - 0.5) * 2.0;

        const y_ref = try alloc.alloc(f32, tc.m * tc.n);
        defer alloc.free(y_ref);
        const dx_ref = try alloc.alloc(f32, tc.m * tc.k);
        defer alloc.free(dx_ref);
        const dsu_ref = try alloc.alloc(f32, tc.k);
        defer alloc.free(dsu_ref);
        const dsv_ref = try alloc.alloc(f32, tc.n);
        defer alloc.free(dsv_ref);

        const w = m5_ops.Pair1{ .trellis_pm = trellis, .suh = suh, .svh = svh, .n = tc.rate };
        try ref_ops.pair1LinearFwd(w, x, y_ref);
        try ref_ops.pair1LinearBwd(w, x, dy, dx_ref, dsv_ref, dsu_ref);

        // Run fused NAX forward + backward in ONE command buffer!
        const e_x = try ctx.acquirePooled(x.len * 4);
        defer ctx.releasePooled(e_x);
        const e_dy = try ctx.acquirePooled(dy.len * 4);
        defer ctx.releasePooled(e_dy);
        const e_tr = try ctx.acquirePooled(trellis.len * 2);
        defer ctx.releasePooled(e_tr);
        const e_suh = try ctx.acquirePooled(suh.len * 2);
        defer ctx.releasePooled(e_suh);
        const e_svh = try ctx.acquirePooled(svh.len * 2);
        defer ctx.releasePooled(e_svh);
        const e_y = try ctx.acquirePooled(y_ref.len * 4);
        defer ctx.releasePooled(e_y);
        const e_raw_out = try ctx.acquirePooled(y_ref.len * 4);
        defer ctx.releasePooled(e_raw_out);
        const e_dx = try ctx.acquirePooled(dx_ref.len * 4);
        defer ctx.releasePooled(e_dx);
        const e_raw_in = try ctx.acquirePooled(dx_ref.len * 4);
        defer ctx.releasePooled(e_raw_in);
        const e_dsu = try ctx.acquirePooled(dsu_ref.len * 4);
        defer ctx.releasePooled(e_dsu);
        const e_dsv = try ctx.acquirePooled(dsv_ref.len * 4);
        defer ctx.releasePooled(e_dsv);

        const fsz = pair1FwdScratchBytes(tc.m, tc.k, tc.n);
        const bsz = pair1BwdScratchBytes(tc.m, tc.k, tc.n);
        const e_sa = try ctx.acquirePooled(@max(fsz.a_bf16_bytes, bsz.db_bf16_bytes));
        defer ctx.releasePooled(e_sa);
        const e_sb = try ctx.acquirePooled(@max(fsz.b_f32_bytes, bsz.da_f32_bytes));
        defer ctx.releasePooled(e_sb);

        uploadSlice(e_x, x);
        uploadSlice(e_dy, dy);
        uploadSlice(e_tr, trellis);
        uploadSlice(e_suh, suh);
        uploadSlice(e_svh, svh);

        const pass = ctx.begin();
        try pair1Fwd(&ctx, pass, spec, tc.m, boundOf(e_x), boundOf(e_tr), boundOf(e_suh), boundOf(e_svh), boundOf(e_y), boundOf(e_raw_out), boundOf(e_sa), boundOf(e_sb), false);
        pass.memoryBarrier();
        try pair1BwdX(&ctx, pass, spec, tc.m, boundOf(e_dy), boundOf(e_tr), boundOf(e_suh), boundOf(e_svh), boundOf(e_dx), boundOf(e_raw_in), boundOf(e_sa), boundOf(e_sb), false);
        pass.memoryBarrier();
        try pair1BwdScales(&ctx, pass, spec, tc.m, boundOf(e_x), boundOf(e_raw_in), boundOf(e_dsu), boundOf(e_dy), boundOf(e_raw_out), boundOf(e_dsv), false);
        try pass.commit().wait();

        const y_got = try alloc.alloc(f32, y_ref.len);
        defer alloc.free(y_got);
        const dx_got = try alloc.alloc(f32, dx_ref.len);
        defer alloc.free(dx_got);
        const dsu_got = try alloc.alloc(f32, dsu_ref.len);
        defer alloc.free(dsu_got);
        const dsv_got = try alloc.alloc(f32, dsv_ref.len);
        defer alloc.free(dsv_got);

        downloadSlice(e_y, y_got);
        downloadSlice(e_dx, dx_got);
        downloadSlice(e_dsu, dsu_got);
        downloadSlice(e_dsv, dsv_got);

        try std.testing.expect(relL2(y_ref, y_got) < 5e-3);
        try std.testing.expect(relL2(dx_ref, dx_got) < 5e-3);
        try std.testing.expect(relL2(dsu_ref, dsu_got) < 5e-3);
        try std.testing.expect(relL2(dsv_ref, dsv_got) < 5e-3);
    }
}

test "tune_m5_nax: PAIR1 ragged multi-expert NAX GEMM fwd & bwd parity" {
    try metal_ctx.requireGpu();
    var ctx = try metal_ctx.Ctx.init(std.testing.allocator);
    defer ctx.deinit();
    if (!hasNax(&ctx)) return error.SkipZigTest;

    const alloc = std.testing.allocator;
    var rng = std.Random.DefaultPrng.init(0x5A17_0002);
    const rand = rng.random();

    const num_experts: usize = 4;
    const k: usize = 256;
    const n: usize = 384;
    const rate: u32 = 42;
    const spec = try Pair1Spec.init(k, n, rate);
    const seg_starts = [_]u32{ 0, 11, 11, 49, 120 }; // includes empty expert + >64 rows expert
    const expert_ids = [_]u32{ 2, 0, 3, 1 };
    const total_m: usize = seg_starts[num_experts];

    const trellis = try alloc.alloc(u16, num_experts * spec.wordsPerExpert());
    defer alloc.free(trellis);
    rand.bytes(std.mem.sliceAsBytes(trellis));

    const x = try alloc.alloc(f32, total_m * k);
    defer alloc.free(x);
    for (x) |*v| v.* = (rand.float(f32) - 0.5) * 2.0;

    const suh = try alloc.alloc(f16, k);
    defer alloc.free(suh);
    const svh = try alloc.alloc(f16, n);
    defer alloc.free(svh);
    @memset(suh, @as(f16, 1.0));
    @memset(svh, @as(f16, 1.0));

    // Upload buffers
    const e_x = try ctx.acquirePooled(x.len * 4);
    defer ctx.releasePooled(e_x);
    const e_a = try ctx.acquirePooled(total_m * k * 2);
    defer ctx.releasePooled(e_a);
    const e_tr = try ctx.acquirePooled(trellis.len * 2);
    defer ctx.releasePooled(e_tr);
    const e_eids = try ctx.acquirePooled(expert_ids.len * 4);
    defer ctx.releasePooled(e_eids);
    const e_starts = try ctx.acquirePooled(seg_starts.len * 4);
    defer ctx.releasePooled(e_starts);
    const e_y_rag = try ctx.acquirePooled(total_m * n * 4);
    defer ctx.releasePooled(e_y_rag);
    const e_y_ref = try ctx.acquirePooled(total_m * n * 4);
    defer ctx.releasePooled(e_y_ref);

    uploadSlice(e_x, x);
    uploadSlice(e_tr, trellis);
    uploadSlice(e_eids, &expert_ids);
    uploadSlice(e_starts, &seg_starts);

    const tile_map = try buildRaggedTileMap(alloc, &seg_starts, 32);
    defer alloc.free(tile_map);
    const e_tm = try ctx.acquirePooled(tile_map.len * @sizeOf(TileMapEntry));
    defer ctx.releasePooled(e_tm);
    uploadSlice(e_tm, tile_map);

    const pass = ctx.begin();
    try encodeScaleBf16(&ctx, pass, boundOf(e_x), null, boundOf(e_a), total_m, k);
    pass.memoryBarrier();
    try pair1RaggedGemm(&ctx, pass, spec, boundOf(e_a), boundOf(e_tr), boundOf(e_eids), boundOf(e_starts), boundOf(e_tm), boundOf(e_y_rag), tile_map.len, 32, false, false);

    // Compare against per-expert single pair1Gemm
    for (0..num_experts) |slot| {
        const s = seg_starts[slot];
        const cnt = seg_starts[slot + 1] - s;
        if (cnt == 0) continue;
        const eid = expert_ids[slot];
        try pair1Gemm(
            &ctx,
            pass,
            spec,
            cnt,
            .{ .buffer = e_a.buf, .offset = @as(usize, s) * k * 2 },
            .{ .buffer = e_tr.buf, .offset = @as(usize, eid) * spec.wordsPerExpert() * 2 },
            .{ .buffer = e_y_ref.buf, .offset = @as(usize, s) * n * 4 },
            false,
            false,
        );
    }
    try pass.commit().wait();

    const y_rag = try alloc.alloc(f32, total_m * n);
    defer alloc.free(y_rag);
    const y_ref = try alloc.alloc(f32, total_m * n);
    defer alloc.free(y_ref);
    downloadSlice(e_y_rag, y_rag);
    downloadSlice(e_y_ref, y_ref);
    try std.testing.expect(relL2(y_ref, y_rag) < 1e-6);

    // Also verify ragged backward (nt=true, bm=64) against per-expert pair1Gemm(nt=true)
    const tile_map64 = try buildRaggedTileMap(alloc, &seg_starts, 64);
    defer alloc.free(tile_map64);
    const e_tm64 = try ctx.acquirePooled(tile_map64.len * @sizeOf(TileMapEntry));
    defer ctx.releasePooled(e_tm64);
    uploadSlice(e_tm64, tile_map64);

    const e_dy_bf = try ctx.acquirePooled(total_m * n * 2);
    defer ctx.releasePooled(e_dy_bf);
    const e_dx_rag = try ctx.acquirePooled(total_m * k * 4);
    defer ctx.releasePooled(e_dx_rag);
    const e_dx_ref = try ctx.acquirePooled(total_m * k * 4);
    defer ctx.releasePooled(e_dx_ref);

    const pass2 = ctx.begin();
    try encodeScaleBf16(&ctx, pass2, boundOf(e_y_rag), null, boundOf(e_dy_bf), total_m, n);
    pass2.memoryBarrier();
    try pair1RaggedGemm(&ctx, pass2, spec, boundOf(e_dy_bf), boundOf(e_tr), boundOf(e_eids), boundOf(e_starts), boundOf(e_tm64), boundOf(e_dx_rag), tile_map64.len, 64, true, false);
    for (0..num_experts) |slot| {
        const s = seg_starts[slot];
        const cnt = seg_starts[slot + 1] - s;
        if (cnt == 0) continue;
        const eid = expert_ids[slot];
        try pair1Gemm(
            &ctx,
            pass2,
            spec,
            cnt,
            .{ .buffer = e_dy_bf.buf, .offset = @as(usize, s) * n * 2 },
            .{ .buffer = e_tr.buf, .offset = @as(usize, eid) * spec.wordsPerExpert() * 2 },
            .{ .buffer = e_dx_ref.buf, .offset = @as(usize, s) * k * 4 },
            true,
            false,
        );
    }
    try pass2.commit().wait();

    const dx_rag = try alloc.alloc(f32, total_m * k);
    defer alloc.free(dx_rag);
    const dx_ref = try alloc.alloc(f32, total_m * k);
    defer alloc.free(dx_ref);
    downloadSlice(e_dx_rag, dx_rag);
    downloadSlice(e_dx_ref, dx_ref);
    try std.testing.expect(relL2(dx_ref, dx_rag) < 1e-6);
}

test "tune_m5_nax: FAST6-G1 fwd/bwdX/bwdScales parity across aligned & unaligned shapes" {
    try metal_ctx.requireGpu();
    var ctx = try metal_ctx.Ctx.init(std.testing.allocator);
    defer ctx.deinit();
    if (!hasNax(&ctx)) return error.SkipZigTest;

    const alloc = std.testing.allocator;
    const ref_ops = m5_ops.Ops{ .allocator = alloc, .ctx = &ctx };
    var rng = std.Random.DefaultPrng.init(0x5A17_0003);
    const rand = rng.random();

    const Case = struct { m: usize, k: usize, n: usize };
    const cases = [_]Case{
        .{ .m = 7, .k = 128, .n = 5 }, // unaligned tiny N
        .{ .m = 33, .k = 256, .n = 37 }, // unaligned prime N
        .{ .m = 64, .k = 512, .n = 256 }, // aligned
        .{ .m = 129, .k = 1024, .n = 512 }, // multi-tile M & N
    };

    for (cases) |tc| {
        const spec = try Fast6Spec.init(tc.k, tc.n);
        const words = try alloc.alloc(i32, tc.n * spec.k_words);
        defer alloc.free(words);
        rand.bytes(std.mem.sliceAsBytes(words));

        const scales = try alloc.alloc(f32, tc.n);
        defer alloc.free(scales);
        for (scales) |*v| v.* = (rand.float(f32) - 0.5) * 0.02;

        const x = try alloc.alloc(f32, tc.m * tc.k);
        defer alloc.free(x);
        const dy = try alloc.alloc(f32, tc.m * tc.n);
        defer alloc.free(dy);
        for (x) |*v| v.* = (rand.float(f32) - 0.5) * 2.0;
        for (dy) |*v| v.* = (rand.float(f32) - 0.5) * 2.0;

        const y_ref = try alloc.alloc(f32, tc.m * tc.n);
        defer alloc.free(y_ref);
        const dx_ref = try alloc.alloc(f32, tc.m * tc.k);
        defer alloc.free(dx_ref);
        const ds_ref = try alloc.alloc(f32, tc.n);
        defer alloc.free(ds_ref);

        const w = m5_ops.Fast6{ .words = words, .scales = scales, .dim = tc.k };
        try ref_ops.fast6G1LinearFwd(w, x, y_ref);
        try ref_ops.fast6G1LinearBwd(w, x, dy, dx_ref, ds_ref);

        const e_x = try ctx.acquirePooled(x.len * 4);
        defer ctx.releasePooled(e_x);
        const e_dy = try ctx.acquirePooled(dy.len * 4);
        defer ctx.releasePooled(e_dy);
        const e_w = try ctx.acquirePooled(words.len * 4);
        defer ctx.releasePooled(e_w);
        const e_sc = try ctx.acquirePooled(scales.len * 4);
        defer ctx.releasePooled(e_sc);
        const e_y = try ctx.acquirePooled(y_ref.len * 4);
        defer ctx.releasePooled(e_y);
        const e_dx = try ctx.acquirePooled(dx_ref.len * 4);
        defer ctx.releasePooled(e_dx);
        const e_ds = try ctx.acquirePooled(ds_ref.len * 4);
        defer ctx.releasePooled(e_ds);

        const e_sx = try ctx.acquirePooled(fast6FwdScratchBytes(tc.m, tc.k));
        defer ctx.releasePooled(e_sx);
        const bsz = fast6BwdXScratchBytes(tc.m, tc.k, tc.n);
        const e_sdy = try ctx.acquirePooled(bsz.dy_bf16_bytes);
        defer ctx.releasePooled(e_sdy);
        const e_sdx = try ctx.acquirePooled(bsz.dx_rot_f32_bytes);
        defer ctx.releasePooled(e_sdx);

        uploadSlice(e_x, x);
        uploadSlice(e_dy, dy);
        uploadSlice(e_w, words);
        uploadSlice(e_sc, scales);

        const pass = ctx.begin();
        try fast6Fwd(&ctx, pass, spec, tc.m, boundOf(e_x), boundOf(e_w), boundOf(e_sc), boundOf(e_y), boundOf(e_sx), false);
        pass.memoryBarrier();
        try fast6BwdX(&ctx, pass, spec, tc.m, boundOf(e_dy), boundOf(e_w), boundOf(e_sc), boundOf(e_dx), boundOf(e_sdy), boundOf(e_sdx), false);
        pass.memoryBarrier();
        try fast6BwdScales(&ctx, pass, spec, tc.m, boundOf(e_x), boundOf(e_dy), boundOf(e_w), boundOf(e_ds), boundOf(e_sx), false);
        try pass.commit().wait();

        const y_got = try alloc.alloc(f32, y_ref.len);
        defer alloc.free(y_got);
        const dx_got = try alloc.alloc(f32, dx_ref.len);
        defer alloc.free(dx_got);
        const ds_got = try alloc.alloc(f32, ds_ref.len);
        defer alloc.free(ds_got);

        downloadSlice(e_y, y_got);
        downloadSlice(e_dx, dx_got);
        downloadSlice(e_ds, ds_got);

        try std.testing.expect(relL2(y_ref, y_got) < 5e-3);
        try std.testing.expect(relL2(dx_ref, dx_got) < 5e-3);
        try std.testing.expect(relL2(ds_ref, ds_got) < 5e-3);

        // Verify add=true accumulation doubles dx and d_scales cleanly
        const pass_add = ctx.begin();
        try fast6BwdX(&ctx, pass_add, spec, tc.m, boundOf(e_dy), boundOf(e_w), boundOf(e_sc), boundOf(e_dx), boundOf(e_sdy), boundOf(e_sdx), true);
        pass_add.memoryBarrier();
        try fast6BwdScales(&ctx, pass_add, spec, tc.m, boundOf(e_x), boundOf(e_dy), boundOf(e_w), boundOf(e_ds), boundOf(e_sx), true);
        try pass_add.commit().wait();
        const dx_got2 = try alloc.alloc(f32, dx_ref.len);
        defer alloc.free(dx_got2);
        const ds_got2 = try alloc.alloc(f32, ds_ref.len);
        defer alloc.free(ds_got2);
        downloadSlice(e_dx, dx_got2);
        downloadSlice(e_ds, ds_got2);
        for (dx_got) |*v| v.* *= 2.0;
        for (ds_got) |*v| v.* *= 2.0;
        try std.testing.expect(relL2(dx_got, dx_got2) < 1e-5);
        try std.testing.expect(relL2(ds_got, ds_got2) < 1e-5);
    }
}

test "tune_m5_nax: microbenchmark vs m5_pair_unpack + m5_fma and FAST6-G1" {
    try metal_ctx.requireGpu();
    var ctx = try metal_ctx.Ctx.init(std.testing.allocator);
    defer ctx.deinit();
    if (!hasNax(&ctx)) return error.SkipZigTest;
    try ensureCompiled(&ctx);

    const alloc = std.testing.allocator;
    const ref_ops = m5_ops.Ops{ .allocator = alloc, .ctx = &ctx };
    var rng = std.Random.DefaultPrng.init(0xBEEF_0005);
    const rand = rng.random();

    // 1. PAIR1 Flash expert shape: M=256, K=1536, N=7168, rate=42
    {
        const m: usize = 256;
        const k: usize = 1536;
        const n: usize = 7168;
        const rate: u32 = 42;
        const spec = try Pair1Spec.init(k, n, rate);
        const trellis = try alloc.alloc(u16, spec.wordsPerExpert());
        defer alloc.free(trellis);
        rand.bytes(std.mem.sliceAsBytes(trellis));
        const suh = try alloc.alloc(f16, k);
        defer alloc.free(suh);
        const svh = try alloc.alloc(f16, n);
        defer alloc.free(svh);
        @memset(suh, @as(f16, 1.0));
        @memset(svh, @as(f16, 1.0));
        const x = try alloc.alloc(f32, m * k);
        defer alloc.free(x);
        const y = try alloc.alloc(f32, m * n);
        defer alloc.free(y);
        for (x) |*v| v.* = (rand.float(f32) - 0.5);

        const w = m5_ops.Pair1{ .trellis_pm = trellis, .suh = suh, .svh = svh, .n = rate };
        // Warmup baseline
        try ref_ops.pair1LinearFwd(w, x, y);
        const iters: usize = 5;
        const t0 = std.Io.Clock.awake.now(std.testing.io);
        for (0..iters) |_| try ref_ops.pair1LinearFwd(w, x, y);
        const t1 = std.Io.Clock.awake.now(std.testing.io);
        const base_ms = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / (@as(f64, iters) * 1e6);

        // Warmup + time fused NAX
        const e_x = try ctx.acquirePooled(x.len * 4);
        defer ctx.releasePooled(e_x);
        const e_tr = try ctx.acquirePooled(trellis.len * 2);
        defer ctx.releasePooled(e_tr);
        const e_suh = try ctx.acquirePooled(suh.len * 2);
        defer ctx.releasePooled(e_suh);
        const e_svh = try ctx.acquirePooled(svh.len * 2);
        defer ctx.releasePooled(e_svh);
        const e_y = try ctx.acquirePooled(y.len * 4);
        defer ctx.releasePooled(e_y);
        const fsz = pair1FwdScratchBytes(m, k, n);
        const e_sa = try ctx.acquirePooled(fsz.a_bf16_bytes);
        defer ctx.releasePooled(e_sa);
        const e_sb = try ctx.acquirePooled(fsz.b_f32_bytes);
        defer ctx.releasePooled(e_sb);
        uploadSlice(e_x, x);
        uploadSlice(e_tr, trellis);
        uploadSlice(e_suh, suh);
        uploadSlice(e_svh, svh);

        {
            const pass = ctx.begin();
            try pair1Fwd(&ctx, pass, spec, m, boundOf(e_x), boundOf(e_tr), boundOf(e_suh), boundOf(e_svh), boundOf(e_y), null, boundOf(e_sa), boundOf(e_sb), false);
            try pass.commit().wait();
        }
        const nax_iters: usize = 20;
        const t2 = std.Io.Clock.awake.now(std.testing.io);
        {
            const pass = ctx.begin();
            for (0..nax_iters) |_| {
                try pair1Fwd(&ctx, pass, spec, m, boundOf(e_x), boundOf(e_tr), boundOf(e_suh), boundOf(e_svh), boundOf(e_y), null, boundOf(e_sa), boundOf(e_sb), false);
            }
            try pass.commit().wait();
        }
        const t3 = std.Io.Clock.awake.now(std.testing.io);
        const nax_ms = @as(f64, @floatFromInt(t2.durationTo(t3).nanoseconds)) / (@as(f64, nax_iters) * 1e6);
        const flops = 2.0 * @as(f64, m) * @as(f64, k) * @as(f64, n);
        const bytes = @as(f64, @floatFromInt(trellis.len * 2 + x.len * 4 + y.len * 4));
        std.debug.print(
            "\n[tune_m5_nax] PAIR1 Flash Fwd ({d}x{d}x{d}, r={d}): base={d:.2}ms  nax={d:.3}ms  speedup={d:.1}x  ({d:.1} TFLOP/s, {d:.0} GB/s)\n",
            .{ m, k, n, rate, base_ms, nax_ms, base_ms / nax_ms, flops / (nax_ms * 1e9), bytes / (nax_ms * 1e6) },
        );

        // PAIR1 Flash Backward (dX + d_suh + d_svh)
        const dx = try alloc.alloc(f32, m * k);
        defer alloc.free(dx);
        const dsu = try alloc.alloc(f32, k);
        defer alloc.free(dsu);
        const dsv = try alloc.alloc(f32, n);
        defer alloc.free(dsv);
        try ref_ops.pair1LinearBwd(w, x, y, dx, dsv, dsu);
        const tb0 = std.Io.Clock.awake.now(std.testing.io);
        for (0..iters) |_| try ref_ops.pair1LinearBwd(w, x, y, dx, dsv, dsu);
        const tb1 = std.Io.Clock.awake.now(std.testing.io);
        const base_bwd_ms = @as(f64, @floatFromInt(tb0.durationTo(tb1).nanoseconds)) / (@as(f64, iters) * 1e6);

        const bsz = pair1BwdScratchBytes(m, k, n);
        const e_db = try ctx.acquirePooled(bsz.db_bf16_bytes);
        defer ctx.releasePooled(e_db);
        const e_da = try ctx.acquirePooled(bsz.da_f32_bytes);
        defer ctx.releasePooled(e_da);
        const e_dx = try ctx.acquirePooled(dx.len * 4);
        defer ctx.releasePooled(e_dx);
        const e_ri = try ctx.acquirePooled(dx.len * 4);
        defer ctx.releasePooled(e_ri);
        const e_dsu = try ctx.acquirePooled(dsu.len * 4);
        defer ctx.releasePooled(e_dsu);
        const e_dsv = try ctx.acquirePooled(dsv.len * 4);
        defer ctx.releasePooled(e_dsv);
        const tb2 = std.Io.Clock.awake.now(std.testing.io);
        {
            const pass = ctx.begin();
            for (0..nax_iters) |_| {
                try pair1BwdX(&ctx, pass, spec, m, boundOf(e_y), boundOf(e_tr), boundOf(e_suh), boundOf(e_svh), boundOf(e_dx), boundOf(e_ri), boundOf(e_db), boundOf(e_da), false);
                pass.memoryBarrier();
                try pair1BwdScales(&ctx, pass, spec, m, boundOf(e_x), boundOf(e_ri), boundOf(e_dsu), boundOf(e_y), boundOf(e_y), boundOf(e_dsv), false);
            }
            try pass.commit().wait();
        }
        const tb3 = std.Io.Clock.awake.now(std.testing.io);
        const nax_bwd_ms = @as(f64, @floatFromInt(tb2.durationTo(tb3).nanoseconds)) / (@as(f64, nax_iters) * 1e6);
        std.debug.print(
            "[tune_m5_nax] PAIR1 Flash Bwd ({d}x{d}x{d}, r={d}): base={d:.2}ms  nax={d:.3}ms  speedup={d:.1}x\n",
            .{ m, k, n, rate, base_bwd_ms, nax_bwd_ms, base_bwd_ms / nax_bwd_ms },
        );
    }

    // 2. FAST6-G1 Flash trunk/head chunk shape: M=256, K=5632, N=4096
    {
        const m: usize = 256;
        const k: usize = 5632;
        const n: usize = 4096;
        const spec = try Fast6Spec.init(k, n);
        const words = try alloc.alloc(i32, n * spec.k_words);
        defer alloc.free(words);
        rand.bytes(std.mem.sliceAsBytes(words));
        const scales = try alloc.alloc(f32, n);
        defer alloc.free(scales);
        @memset(scales, 0.005);
        const x = try alloc.alloc(f32, m * k);
        defer alloc.free(x);
        const y = try alloc.alloc(f32, m * n);
        defer alloc.free(y);
        for (x) |*v| v.* = (rand.float(f32) - 0.5);

        const w = m5_ops.Fast6{ .words = words, .scales = scales, .dim = k };
        try ref_ops.fast6G1LinearFwd(w, x, y);
        const iters: usize = 5;
        const t0 = std.Io.Clock.awake.now(std.testing.io);
        for (0..iters) |_| try ref_ops.fast6G1LinearFwd(w, x, y);
        const t1 = std.Io.Clock.awake.now(std.testing.io);
        const base_ms = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / (@as(f64, iters) * 1e6);

        const e_x = try ctx.acquirePooled(x.len * 4);
        defer ctx.releasePooled(e_x);
        const e_w = try ctx.acquirePooled(words.len * 4);
        defer ctx.releasePooled(e_w);
        const e_sc = try ctx.acquirePooled(scales.len * 4);
        defer ctx.releasePooled(e_sc);
        const e_y = try ctx.acquirePooled(y.len * 4);
        defer ctx.releasePooled(e_y);
        const e_sx = try ctx.acquirePooled(fast6FwdScratchBytes(m, k));
        defer ctx.releasePooled(e_sx);
        uploadSlice(e_x, x);
        uploadSlice(e_w, words);
        uploadSlice(e_sc, scales);

        {
            const pass = ctx.begin();
            try fast6Fwd(&ctx, pass, spec, m, boundOf(e_x), boundOf(e_w), boundOf(e_sc), boundOf(e_y), boundOf(e_sx), false);
            try pass.commit().wait();
        }
        const nax_iters: usize = 20;
        const t2 = std.Io.Clock.awake.now(std.testing.io);
        {
            const pass = ctx.begin();
            for (0..nax_iters) |_| {
                try fast6Fwd(&ctx, pass, spec, m, boundOf(e_x), boundOf(e_w), boundOf(e_sc), boundOf(e_y), boundOf(e_sx), false);
            }
            try pass.commit().wait();
        }
        const t3 = std.Io.Clock.awake.now(std.testing.io);
        const nax_ms = @as(f64, @floatFromInt(t2.durationTo(t3).nanoseconds)) / (@as(f64, nax_iters) * 1e6);
        const flops = 2.0 * @as(f64, m) * @as(f64, k) * @as(f64, n);
        const bytes = @as(f64, @floatFromInt(words.len * 4 + x.len * 4 + y.len * 4));
        std.debug.print(
            "[tune_m5_nax] FAST6-G1 Flash Fwd ({d}x{d}x{d}): base={d:.2}ms  nax={d:.3}ms  speedup={d:.1}x  ({d:.1} TFLOP/s, {d:.0} GB/s)\n",
            .{ m, k, n, base_ms, nax_ms, base_ms / nax_ms, flops / (nax_ms * 1e9), bytes / (nax_ms * 1e6) },
        );

        // FAST6-G1 Flash Backward (dX + dScales)
        const dx = try alloc.alloc(f32, m * k);
        defer alloc.free(dx);
        const ds = try alloc.alloc(f32, n);
        defer alloc.free(ds);
        try ref_ops.fast6G1LinearBwd(w, x, y, dx, ds);
        const tb0 = std.Io.Clock.awake.now(std.testing.io);
        for (0..iters) |_| try ref_ops.fast6G1LinearBwd(w, x, y, dx, ds);
        const tb1 = std.Io.Clock.awake.now(std.testing.io);
        const base_bwd_ms = @as(f64, @floatFromInt(tb0.durationTo(tb1).nanoseconds)) / (@as(f64, iters) * 1e6);

        const bsz = fast6BwdXScratchBytes(m, k, n);
        const e_sdy = try ctx.acquirePooled(bsz.dy_bf16_bytes);
        defer ctx.releasePooled(e_sdy);
        const e_sdx = try ctx.acquirePooled(bsz.dx_rot_f32_bytes);
        defer ctx.releasePooled(e_sdx);
        const e_dx = try ctx.acquirePooled(dx.len * 4);
        defer ctx.releasePooled(e_dx);
        const e_ds = try ctx.acquirePooled(ds.len * 4);
        defer ctx.releasePooled(e_ds);
        const tb2 = std.Io.Clock.awake.now(std.testing.io);
        {
            const pass = ctx.begin();
            for (0..nax_iters) |_| {
                try fast6BwdX(&ctx, pass, spec, m, boundOf(e_y), boundOf(e_w), boundOf(e_sc), boundOf(e_dx), boundOf(e_sdy), boundOf(e_sdx), false);
                pass.memoryBarrier();
                try fast6BwdScales(&ctx, pass, spec, m, boundOf(e_x), boundOf(e_y), boundOf(e_w), boundOf(e_ds), boundOf(e_sx), false);
            }
            try pass.commit().wait();
        }
        const tb3 = std.Io.Clock.awake.now(std.testing.io);
        const nax_bwd_ms = @as(f64, @floatFromInt(tb2.durationTo(tb3).nanoseconds)) / (@as(f64, nax_iters) * 1e6);
        std.debug.print(
            "[tune_m5_nax] FAST6-G1 Flash Bwd ({d}x{d}x{d}): base={d:.2}ms  nax={d:.3}ms  speedup={d:.1}x\n",
            .{ m, k, n, base_bwd_ms, nax_bwd_ms, base_bwd_ms / nax_bwd_ms },
        );
    }
}
