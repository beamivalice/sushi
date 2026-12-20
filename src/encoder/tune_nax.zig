//! Metal 4 NAX + Fused On-The-Fly STQ Decode kernels for `bento tune`.
//!
//! Self-contained Metal 4 (`languageVersion = 4 << 16`, `mpp::tensor_ops::matmul2d`) kernel module
//! providing:
//! 1. Fused on-the-fly STQ decode (`pair1` / `spec1`, `.pack` / `.pair_major`) + NAX GEMM
//!    (`nax_stq_linear_f16[_nt]`, `nax_stq_ragged_f16[_32|_64][_nt]`) with zero decoded-weight DRAM scratch.
//! 2. Zero-TG, zero-barrier Dense BF16 (`nax_dense_bf16_nt`) and Cached F16 (`nax_linear_f16[_nt]`) NAX GEMMs.
//! 3. Fast Half/NAX Sparse MQA Attention forward and zero-atomic backward
//!    (`nax_mqa_attn_fwd`, `nax_mqa_attn_bwd_dq`, `nax_mqa_attn_bwd_dk_win`, `nax_mqa_attn_bwd_dckv`).
//!
//! All kernels use direct `execution_simdgroup` `16x32x16` cooperative NAX tensors (`Alloca=0` in AIR).
const std = @import("std");
const expectError = @import("test_expect.zig").expectError;
const metal_ctx = @import("metal_ctx.zig");
const common = @import("tune_metal_common.zig");
const metal = metal_ctx.metal;
const tune_ops = @import("tune_ops.zig");
const exl3 = @import("sushi_exl3");
const fmt = exl3.format;

pub const Bound = common.Bound;

pub const TileMapEntry = extern struct {
    slot: u32,
    row_off: u32,
};

pub const StqDecodeSpec = struct {
    experts: u32,
    it: u32,
    ot: u32,
    n_hw: u32,
    pair_major: bool,
    pair1: bool,
    mask: u32,
    mult: u32,
    rot: u32,
    lo: u32,
    hi: u32,
    scale: f32,
};

pub const MqaConfig = struct {
    rows: u32,
    heads: u32,
    dim: u32,
    seq_len: u32,
    total_kv: u32,
    n_ckv: u32,
    window: u32,
    topk: u32,
    row_offset: u32 = 0,
    scale: f32,

    pub fn fromMqa(a: tune_ops.Mqa, rows: usize) !MqaConfig {
        const d = a.dim;
        const h = a.sink.len;
        if (d == 0 or d > 512 or h == 0 or a.seq_len == 0 or a.kv.len == 0 or a.kv.len % d != 0 or
            rows == 0 or a.q.len < rows * h * d) return error.ShapeMismatch;
        const total = a.kv.len / d;
        if (total % a.seq_len != 0 or rows > total or a.row_offset > total - rows or
            a.sel.len % rows != 0 or a.ckv.len % d != 0) return error.ShapeMismatch;
        const batch_n = total / a.seq_len;
        if (a.ckv.len / d % batch_n != 0) return error.ShapeMismatch;
        const n_ckv = a.ckv.len / d / batch_n;
        const topk = a.sel.len / rows;
        for (a.sel) |id| if (id >= 0 and @as(usize, @intCast(id)) >= n_ckv) return error.IndexShapeMismatch;
        return .{
            .rows = @intCast(rows),
            .heads = @intCast(h),
            .dim = @intCast(d),
            .seq_len = @intCast(a.seq_len),
            .total_kv = @intCast(total),
            .n_ckv = @intCast(n_ckv),
            .window = @intCast(@min(a.window, a.seq_len)),
            .topk = @intCast(topk),
            .row_offset = @intCast(a.row_offset),
            .scale = 1.0 / @sqrt(@as(f32, @floatFromInt(d))),
        };
    }

    pub fn dimPad(self: MqaConfig) u32 {
        return alignUp32(self.dim);
    }

    pub fn headsPad(self: MqaConfig) u32 {
        return alignUp32(self.heads);
    }

    pub fn ckvBlocks(self: MqaConfig) u32 {
        return (self.n_ckv / 32) + @intFromBool(self.n_ckv % 32 != 0);
    }
};

pub const MqaFwdScratchSizes = struct {
    q_h_bytes: usize,
    kv_h_bytes: usize,
    ckv_h_bytes: usize,
};

pub const MqaFwdBufs = struct {
    q: Bound,
    kv: Bound,
    ckv: Bound,
    sel: Bound,
    sink: Bound,
    y: Bound,
    lse: Bound,
    q_h: Bound,
    kv_h: Bound,
    ckv_h: Bound,
};

pub const MqaBwdScratchSizes = struct {
    q_h_bytes: usize,
    dy_h_bytes: usize,
    kv_h_bytes: usize,
    ckv_h_bytes: usize,
    centers_bytes: usize,
    dy_scale_bytes: usize,
    dsink_partial_bytes: usize,
    dy_block_max_bytes: usize,
    g_scale_bytes: usize,
    block_masks_bytes: usize,
    dup_list_bytes: usize,
    dup_count_bytes: usize,
};

pub const MqaBwdBufs = struct {
    q: Bound,
    kv: Bound,
    ckv: Bound,
    sel: Bound,
    sink: Bound,
    y: Bound,
    lse: Bound,
    dy: Bound,
    dq: Bound,
    dkv: Bound,
    dckv: Bound,
    dsink: Bound,
    q_h: Bound,
    dy_h: Bound,
    kv_h: Bound,
    ckv_h: Bound,
    centers: Bound,
    dy_scale: Bound,
    dsink_partial: Bound,
    dy_block_max: Bound,
    g_scale: Bound,
    block_masks: Bound,
    dup_list: Bound,
    dup_count: Bound,
};

const StqParams = extern struct {
    m: u32 = 0,
    k: u32 = 0,
    n: u32 = 0,
    groups: u32 = 0,
    it: u32 = 0,
    ot: u32 = 0,
    n_hw: u32 = 0,
    pair_major: u32 = 0,
    mask: u32 = 0,
    mult: u32 = 0,
    rot: u32 = 0,
    lo: u32 = 0,
    hi: u32 = 0,
    scale: f32 = 0,
    num_tiles: u32 = 0,
    _pad: u32 = 0,
};

const DenseParams = extern struct {
    m: u32 = 0,
    n: u32 = 0,
    k: u32 = 0,
    groups: u32 = 0,
    add: u32 = 0,
    _pad: u32 = 0,
};

const MqaParams = extern struct {
    rows: u32 = 0,
    heads: u32 = 0,
    heads_pad: u32 = 0,
    dim: u32 = 0,
    dim_pad: u32 = 0,
    seq_len: u32 = 0,
    total_kv: u32 = 0,
    n_ckv: u32 = 0,
    n_blocks: u32 = 0,
    window: u32 = 0,
    topk: u32 = 0,
    row_offset: u32 = 0,
    scale: f32 = 0,
    max_dups: u32 = 0,
    n_items: u32 = 0,
    _pad: u32 = 0,
};

const prefix = "tune_nax";

const entries = [_][:0]const u8{
    "nax_stq_linear_f16_pair1",
    "nax_stq_linear_f16_spec1",
    "nax_stq_linear_f16_nt_pair1",
    "nax_stq_linear_f16_nt_spec1",
    "nax_stq_ragged_f16_64_pair1",
    "nax_stq_ragged_f16_64_spec1",
    "nax_stq_ragged_f16_64_nt_pair1",
    "nax_stq_ragged_f16_64_nt_spec1",
    "nax_stq_ragged_f16_32_pair1",
    "nax_stq_ragged_f16_32_spec1",
    "nax_stq_ragged_f16_32_nt_pair1",
    "nax_stq_ragged_f16_32_nt_spec1",
    "nax_dense_bf16_nt",
    "nax_linear_f16",
    "nax_linear_f16_nt",
    "nax_mqa_cast_rows_f16",
    "nax_mqa_cast_q_f16",
    "nax_mqa_attn_fwd",
    "nax_mqa_prep_bwd",
    "nax_mqa_finish_prep",
    "nax_mqa_attn_bwd_dq",
    "nax_mqa_attn_bwd_dk_win",
    "nax_mqa_ckv_zero_masks",
    "nax_mqa_ckv_build_masks",
    "nax_mqa_attn_bwd_dckv",
    "nax_mqa_attn_bwd_dckv_dups",
};

fn alignUp32(x: u32) u32 {
    return (x + 31) & ~@as(u32, 31);
}

fn divCeil(a: usize, b: usize) usize {
    return (a + b - 1) / b;
}

/// Returns true when the Metal device supports Apple10 NAX + Metal 4.
pub fn available(ctx: *metal_ctx.Ctx) bool {
    return ctx.dev.supportsNax();
}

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

/// Extracts STQ decode metadata matching `tune_ops.decodeParams`.
pub fn stqDecodeSpec(codes: tune_ops.Codes) !StqDecodeSpec {
    const b = codes.bank;
    const count = b.experts * b.it * b.ot;
    if ((b.order == .pair_major and b.ot % 2 != 0) or codes.words.len != count * b.n) return error.ShapeMismatch;
    const rate = fmt.kFromPackedDim(b.n) orelse return error.InvalidRate;
    const win = b.window.effectiveForRate(rate);
    const pair1 = codes.codebook == .pair1;
    const dec = fmt.Decode{
        .codebook = if (pair1) .pair1 else .spec1,
        .window = win,
        .table = if (pair1) null else b.table orelse if (win == .w16) exl3.codebook_tables.indexOf("spec1-w16") else exl3.codebook_tables.indexOf("spec1-w15"),
    };
    var spec = StqDecodeSpec{
        .experts = @intCast(b.experts),
        .it = @intCast(b.it),
        .ot = @intCast(b.ot),
        .n_hw = @intCast(b.n),
        .pair_major = b.order == .pair_major,
        .pair1 = pair1,
        .mask = win.mask(),
        .mult = 0,
        .rot = 0,
        .lo = 0,
        .hi = 0,
        .scale = 0,
    };
    if (pair1) {
        if (win != .w16 and win != .w18) return error.InvalidWindow;
        if (win == .w18 and b.n < 44) return error.InvalidRate;
        const row = fmt.pair1Pair(rate) orelse return error.InvalidRate;
        spec.mult = row.mult;
        spec.rot = row.rot;
        spec.lo = row.mask0;
        spec.hi = row.mask1;
        spec.scale = @floatFromInt(row.scale);
    } else {
        if (win == .w18 or b.window == .w16_18) return error.InvalidWindow;
        const row = dec.hashMask(rate) orelse return error.InvalidRate;
        spec.mult = row.mult;
        spec.lo = row.mask;
        spec.scale = @floatFromInt(row.scale);
    }
    return spec;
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

/// Encodes fused on-the-fly STQ decode + Metal 4 NAX GEMM (`[M, G*K] x [G, K, N] -> [M, G*N]`).
/// When `nt` is true, computes backward `[M, G*N_fwd] x [G, K_fwd, N_fwd]^T -> [M, G*K_fwd]`.
pub fn encodeStqLinear(
    ctx: *metal_ctx.Ctx,
    pass: metal.Pass,
    x: Bound,
    codes: Bound,
    y: Bound,
    spec: StqDecodeSpec,
    m: usize,
    groups: usize,
    nt: bool,
) !void {
    if (m == 0 or groups == 0) return;
    if (groups != spec.experts) return error.ShapeMismatch;
    const k: usize = if (nt) @as(usize, spec.ot) * 16 else @as(usize, spec.it) * 16;
    const n: usize = if (nt) @as(usize, spec.it) * 16 else @as(usize, spec.ot) * 16;
    const pipe = if (nt)
        (if (spec.pair1) try getPipe(ctx, "nax_stq_linear_f16_nt_pair1") else try getPipe(ctx, "nax_stq_linear_f16_nt_spec1"))
    else
        (if (spec.pair1) try getPipe(ctx, "nax_stq_linear_f16_pair1") else try getPipe(ctx, "nax_stq_linear_f16_spec1"));
    const p = StqParams{
        .m = @intCast(m),
        .k = @intCast(k),
        .n = @intCast(n),
        .groups = @intCast(groups),
        .it = spec.it,
        .ot = spec.ot,
        .n_hw = spec.n_hw,
        .pair_major = @intFromBool(spec.pair_major),
        .mask = spec.mask,
        .mult = spec.mult,
        .rot = spec.rot,
        .lo = spec.lo,
        .hi = spec.hi,
        .scale = spec.scale,
    };
    pass.pipeline(pipe);
    pass.buffer(x.buffer, x.offset, 0);
    pass.buffer(codes.buffer, codes.offset, 1);
    pass.buffer(y.buffer, y.offset, 2);
    pass.constant(p, 3);
    pass.dispatchGroups(.{
        .x = divCeil(n, 64),
        .y = divCeil(m, 64),
        .z = groups,
    }, .{ .x = 128 });
}

/// Encodes fused on-the-fly STQ decode + Metal 4 NAX ragged GEMM over ALL active experts in one launch.
/// `expert_ids` maps compact active slot `0..active_e-1` -> expert index `0..spec.experts-1` in `codes`.
/// `tile_map` holds `num_m_tiles` `{ slot, row_off }` entries built with tile height `bm` (`32` or `64`).
pub fn encodeStqRagged(
    ctx: *metal_ctx.Ctx,
    pass: metal.Pass,
    x: Bound,
    codes: Bound,
    expert_ids: Bound,
    seg_starts: Bound,
    tile_map: Bound,
    y: Bound,
    spec: StqDecodeSpec,
    num_m_tiles: usize,
    bm: u32,
    nt: bool,
) !void {
    if (num_m_tiles == 0) return;
    if (bm != 32 and bm != 64) return error.ShapeMismatch;
    const k: usize = if (nt) @as(usize, spec.ot) * 16 else @as(usize, spec.it) * 16;
    const n: usize = if (nt) @as(usize, spec.it) * 16 else @as(usize, spec.ot) * 16;
    const pipe = if (bm == 32)
        (if (nt)
            (if (spec.pair1) try getPipe(ctx, "nax_stq_ragged_f16_32_nt_pair1") else try getPipe(ctx, "nax_stq_ragged_f16_32_nt_spec1"))
        else
            (if (spec.pair1) try getPipe(ctx, "nax_stq_ragged_f16_32_pair1") else try getPipe(ctx, "nax_stq_ragged_f16_32_spec1")))
    else
        (if (nt)
            (if (spec.pair1) try getPipe(ctx, "nax_stq_ragged_f16_64_nt_pair1") else try getPipe(ctx, "nax_stq_ragged_f16_64_nt_spec1"))
        else
            (if (spec.pair1) try getPipe(ctx, "nax_stq_ragged_f16_64_pair1") else try getPipe(ctx, "nax_stq_ragged_f16_64_spec1")));
    const p = StqParams{
        .k = @intCast(k),
        .n = @intCast(n),
        .it = spec.it,
        .ot = spec.ot,
        .n_hw = spec.n_hw,
        .pair_major = @intFromBool(spec.pair_major),
        .mask = spec.mask,
        .mult = spec.mult,
        .rot = spec.rot,
        .lo = spec.lo,
        .hi = spec.hi,
        .scale = spec.scale,
        .num_tiles = @intCast(num_m_tiles),
    };
    pass.pipeline(pipe);
    pass.buffer(x.buffer, x.offset, 0);
    pass.buffer(codes.buffer, codes.offset, 1);
    pass.buffer(expert_ids.buffer, expert_ids.offset, 2);
    pass.buffer(seg_starts.buffer, seg_starts.offset, 3);
    pass.buffer(tile_map.buffer, tile_map.offset, 4);
    pass.buffer(y.buffer, y.offset, 5);
    pass.constant(p, 6);
    pass.dispatchGroups(.{
        .x = divCeil(n, 64),
        .y = num_m_tiles,
        .z = 1,
    }, .{ .x = 128 });
}

/// Encodes NAX BF16 transposed-weight dense GEMM: `x: f32[M, K] x w: bf16[N, K]^T -> y: f32[M, N]`.
pub fn encodeDenseBf16Nt(
    ctx: *metal_ctx.Ctx,
    pass: metal.Pass,
    x: Bound,
    w: Bound,
    y: Bound,
    m: usize,
    n: usize,
    k: usize,
    add: bool,
) !void {
    if (m == 0 or n == 0 or k == 0) return;
    const pipe = try getPipe(ctx, "nax_dense_bf16_nt");
    const p = DenseParams{
        .m = @intCast(m),
        .n = @intCast(n),
        .k = @intCast(k),
        .groups = 1,
        .add = @intFromBool(add),
    };
    pass.pipeline(pipe);
    pass.buffer(x.buffer, x.offset, 0);
    pass.buffer(w.buffer, w.offset, 1);
    pass.buffer(y.buffer, y.offset, 2);
    pass.constant(p, 3);
    pass.dispatchGroups(.{
        .x = divCeil(m, 128),
        .y = divCeil(n, 64),
        .z = 1,
    }, .{ .x = 128 });
}

/// Encodes NAX F16 GEMM: `x: f16[M, G*K] x a: f16[G, K, N] -> y: f32[M, G*N]` (or `a^T` when `nt=true`).
pub fn encodeLinearF16(
    ctx: *metal_ctx.Ctx,
    pass: metal.Pass,
    x: Bound,
    a: Bound,
    y: Bound,
    m: usize,
    groups: usize,
    k: usize,
    n: usize,
    nt: bool,
) !void {
    if (m == 0 or groups == 0 or k == 0 or n == 0) return;
    const pipe = if (nt) try getPipe(ctx, "nax_linear_f16_nt") else try getPipe(ctx, "nax_linear_f16");
    const p = DenseParams{
        .m = @intCast(m),
        .n = @intCast(n),
        .k = @intCast(k),
        .groups = @intCast(groups),
        .add = 0,
    };
    pass.pipeline(pipe);
    pass.buffer(x.buffer, x.offset, 0);
    pass.buffer(a.buffer, a.offset, 1);
    pass.buffer(y.buffer, y.offset, 2);
    pass.constant(p, 3);
    pass.dispatchGroups(.{
        .x = divCeil(m, 128),
        .y = divCeil(n, 64),
        .z = groups,
    }, .{ .x = 128 });
}

/// Scratch buffer byte sizes required by `encodeMqaAttnFwd`.
pub fn mqaFwdScratchSizes(cfg: MqaConfig) MqaFwdScratchSizes {
    const dp: usize = cfg.dimPad();
    const hp: usize = cfg.headsPad();
    const batch_n: usize = cfg.total_kv / cfg.seq_len;
    const total_ckv: usize = batch_n * cfg.n_ckv;
    return .{
        .q_h_bytes = @max(@as(usize, cfg.rows) * hp * dp * @sizeOf(f16), 16),
        .kv_h_bytes = @max((@as(usize, cfg.total_kv) + 32) * dp * @sizeOf(f16), 16),
        .ckv_h_bytes = @max((total_ckv + 32) * dp * @sizeOf(f16), 16),
    };
}

/// Exact worst-case number of duplicate compressed-key entries across all rows.
/// Each duplicate requires an earlier occurrence in the same row, so at most
/// `rows * (topk - 1)` duplicates can ever be emitted (never capped at `1 << 20`).
pub fn mqaBwdMaxDups(cfg: MqaConfig) !u32 {
    if (cfg.rows == 0 or cfg.topk <= 1 or cfg.n_ckv == 0) return 0;
    const dups = std.math.mul(usize, cfg.rows, cfg.topk - 1) catch return error.Overflow;
    if (dups > std.math.maxInt(u32)) return error.Overflow;
    return @intCast(dups);
}

/// Exact number of 32-bit block-mask words required for sparse compressed-key backward.
/// Checked against `u32` limits so `MqaParams.n_items` can never overflow or truncate.
pub fn mqaBwdMaskWords(cfg: MqaConfig) !u32 {
    if (cfg.rows == 0 or cfg.topk == 0 or cfg.n_ckv == 0) return 0;
    const words = std.math.mul(usize, cfg.rows, cfg.ckvBlocks()) catch return error.Overflow;
    if (words > std.math.maxInt(u32)) return error.Overflow;
    return @intCast(words);
}

/// Scratch buffer byte sizes required by `encodeMqaAttnBwd`.
pub fn mqaBwdScratchSizes(cfg: MqaConfig) MqaBwdScratchSizes {
    const dp: usize = cfg.dimPad();
    const hp: usize = cfg.headsPad();
    const batch_n: usize = cfg.total_kv / cfg.seq_len;
    const total_ckv: usize = batch_n * cfg.n_ckv;
    const q_rows: usize = @as(usize, cfg.rows) * cfg.heads;
    const n_blocks: usize = cfg.ckvBlocks();
    const max_dups: usize = if (cfg.rows > 0 and cfg.topk > 1 and cfg.n_ckv > 0)
        @as(usize, cfg.rows) * @as(usize, cfg.topk - 1)
    else
        0;
    return .{
        .q_h_bytes = @max(@as(usize, cfg.rows) * hp * dp * @sizeOf(f16), 16),
        .dy_h_bytes = @max(@as(usize, cfg.rows) * hp * dp * @sizeOf(f16), 16),
        .kv_h_bytes = @max((@as(usize, cfg.total_kv) + 32) * dp * @sizeOf(f16), 16),
        .ckv_h_bytes = @max((total_ckv + 32) * dp * @sizeOf(f16), 16),
        .centers_bytes = @max(q_rows * @sizeOf(f32), 16),
        .dy_scale_bytes = @max(q_rows * @sizeOf(f32), 16),
        .dsink_partial_bytes = @max(q_rows * @sizeOf(f32), 16),
        .dy_block_max_bytes = @max(q_rows * @sizeOf(f32), 16),
        .g_scale_bytes = 16,
        .block_masks_bytes = @max(@as(usize, cfg.rows) * @max(n_blocks, 1) * @sizeOf(u32), 16),
        .dup_list_bytes = @max(max_dups * 2 * @sizeOf(u32), 16),
        .dup_count_bytes = 16,
    };
}

/// Encodes Half/NAX Sparse MQA Attention forward (`q, kv, ckv, sel, sink -> y, lse`).
pub fn encodeMqaAttnFwd(
    ctx: *metal_ctx.Ctx,
    pass: metal.Pass,
    b: MqaFwdBufs,
    cfg: MqaConfig,
) !void {
    const dp = cfg.dimPad();
    const hp = cfg.headsPad();
    const batch_n = cfg.total_kv / cfg.seq_len;
    const total_ckv = batch_n * cfg.n_ckv;
    var p = MqaParams{
        .rows = cfg.rows,
        .heads = cfg.heads,
        .heads_pad = hp,
        .dim = cfg.dim,
        .dim_pad = dp,
        .seq_len = cfg.seq_len,
        .total_kv = cfg.total_kv,
        .n_ckv = cfg.n_ckv,
        .n_blocks = cfg.ckvBlocks(),
        .window = cfg.window,
        .topk = cfg.topk,
        .row_offset = cfg.row_offset,
        .scale = cfg.scale,
    };

    const p_cast_q = try getPipe(ctx, "nax_mqa_cast_q_f16");
    pass.pipeline(p_cast_q);
    pass.buffer(b.q.buffer, b.q.offset, 0);
    pass.buffer(b.q_h.buffer, b.q_h.offset, 1);
    pass.constant(p, 2);
    pass.dispatchGroups(.{ .x = @as(usize, cfg.rows) * hp }, .{ .x = 128 });

    const p_cast_rows = try getPipe(ctx, "nax_mqa_cast_rows_f16");
    p.n_items = cfg.total_kv;
    pass.pipeline(p_cast_rows);
    pass.buffer(b.kv.buffer, b.kv.offset, 0);
    pass.buffer(b.kv_h.buffer, b.kv_h.offset, 1);
    pass.constant(p, 2);
    pass.dispatchGroups(.{ .x = @as(usize, cfg.total_kv) + 32 }, .{ .x = 128 });

    if (total_ckv > 0) {
        p.n_items = total_ckv;
        pass.pipeline(p_cast_rows);
        pass.buffer(b.ckv.buffer, b.ckv.offset, 0);
        pass.buffer(b.ckv_h.buffer, b.ckv_h.offset, 1);
        pass.constant(p, 2);
        pass.dispatchGroups(.{ .x = @as(usize, total_ckv) + 32 }, .{ .x = 128 });
    }

    pass.memoryBarrier();

    // Each TG owns 1 query r and 16 heads (4 SGs x 128 dims = full 512 dims)
    const p_fwd = try getPipe(ctx, "nax_mqa_attn_fwd");
    const h_blocks = divCeil(cfg.heads, 16);
    pass.pipeline(p_fwd);
    pass.buffer(b.q_h.buffer, b.q_h.offset, 0);
    pass.buffer(b.kv_h.buffer, b.kv_h.offset, 1);
    pass.buffer(b.ckv_h.buffer, b.ckv_h.offset, 2);
    pass.buffer(b.sel.buffer, b.sel.offset, 3);
    pass.buffer(b.sink.buffer, b.sink.offset, 4);
    pass.buffer(b.y.buffer, b.y.offset, 5);
    pass.buffer(b.lse.buffer, b.lse.offset, 6);
    pass.constant(p, 7);
    pass.dispatchGroups(.{ .x = @as(usize, cfg.rows) * h_blocks }, .{ .x = 128 });
}

/// Encodes Half/NAX Sparse MQA Attention backward (accumulates into `dq, dkv, dckv, dsink`, zero global atomics on `dkv`/`dckv`).
pub fn encodeMqaAttnBwd(
    ctx: *metal_ctx.Ctx,
    pass: metal.Pass,
    b: MqaBwdBufs,
    cfg: MqaConfig,
) !void {
    const dp = cfg.dimPad();
    const hp = cfg.headsPad();
    const batch_n = cfg.total_kv / cfg.seq_len;
    const total_ckv = batch_n * cfg.n_ckv;
    const n_blocks = cfg.ckvBlocks();
    const max_dups: u32 = try mqaBwdMaxDups(cfg);
    const mask_words: u32 = try mqaBwdMaskWords(cfg);
    var p = MqaParams{
        .rows = cfg.rows,
        .heads = cfg.heads,
        .heads_pad = hp,
        .dim = cfg.dim,
        .dim_pad = dp,
        .seq_len = cfg.seq_len,
        .total_kv = cfg.total_kv,
        .n_ckv = cfg.n_ckv,
        .n_blocks = n_blocks,
        .window = cfg.window,
        .topk = cfg.topk,
        .row_offset = cfg.row_offset,
        .scale = cfg.scale,
        .max_dups = max_dups,
    };

    const p_cast_rows = try getPipe(ctx, "nax_mqa_cast_rows_f16");
    p.n_items = cfg.total_kv;
    pass.pipeline(p_cast_rows);
    pass.buffer(b.kv.buffer, b.kv.offset, 0);
    pass.buffer(b.kv_h.buffer, b.kv_h.offset, 1);
    pass.constant(p, 2);
    pass.dispatchGroups(.{ .x = @as(usize, cfg.total_kv) + 32 }, .{ .x = 128 });

    if (total_ckv > 0) {
        p.n_items = total_ckv;
        pass.pipeline(p_cast_rows);
        pass.buffer(b.ckv.buffer, b.ckv.offset, 0);
        pass.buffer(b.ckv_h.buffer, b.ckv_h.offset, 1);
        pass.constant(p, 2);
        pass.dispatchGroups(.{ .x = @as(usize, total_ckv) + 32 }, .{ .x = 128 });
    }

    const p_prep = try getPipe(ctx, "nax_mqa_prep_bwd");
    pass.pipeline(p_prep);
    pass.buffer(b.q.buffer, b.q.offset, 0);
    pass.buffer(b.y.buffer, b.y.offset, 1);
    pass.buffer(b.dy.buffer, b.dy.offset, 2);
    pass.buffer(b.lse.buffer, b.lse.offset, 3);
    pass.buffer(b.sink.buffer, b.sink.offset, 4);
    pass.buffer(b.q_h.buffer, b.q_h.offset, 5);
    pass.buffer(b.dy_h.buffer, b.dy_h.offset, 6);
    pass.buffer(b.centers.buffer, b.centers.offset, 7);
    pass.buffer(b.dy_scale.buffer, b.dy_scale.offset, 8);
    pass.buffer(b.dsink_partial.buffer, b.dsink_partial.offset, 9);
    pass.buffer(b.dy_block_max.buffer, b.dy_block_max.offset, 10);
    pass.constant(p, 11);
    pass.dispatchGroups(.{ .x = @as(usize, cfg.rows) * hp }, .{ .x = 128 });

    const has_sparse = cfg.topk > 0 and cfg.n_ckv > 0;
    if (has_sparse) {
        const p_zero = try getPipe(ctx, "nax_mqa_ckv_zero_masks");
        p.n_items = mask_words;
        pass.pipeline(p_zero);
        pass.buffer(b.block_masks.buffer, b.block_masks.offset, 0);
        pass.buffer(b.dup_count.buffer, b.dup_count.offset, 1);
        pass.constant(p, 2);
        pass.dispatchGroups(.{ .x = divCeil(@as(usize, mask_words), 128) }, .{ .x = 128 });
    }

    pass.memoryBarrier();

    const p_fin = try getPipe(ctx, "nax_mqa_finish_prep");
    pass.pipeline(p_fin);
    pass.buffer(b.dsink_partial.buffer, b.dsink_partial.offset, 0);
    pass.buffer(b.dy_block_max.buffer, b.dy_block_max.offset, 1);
    pass.buffer(b.dsink.buffer, b.dsink.offset, 2);
    pass.buffer(b.g_scale.buffer, b.g_scale.offset, 3);
    pass.constant(p, 4);
    pass.dispatchGroups(.{ .x = @as(usize, cfg.heads) + 1 }, .{ .x = 128 });

    if (has_sparse) {
        const p_mask = try getPipe(ctx, "nax_mqa_ckv_build_masks");
        pass.pipeline(p_mask);
        pass.buffer(b.sel.buffer, b.sel.offset, 0);
        pass.buffer(b.block_masks.buffer, b.block_masks.offset, 1);
        pass.buffer(b.dup_list.buffer, b.dup_list.offset, 2);
        pass.buffer(b.dup_count.buffer, b.dup_count.offset, 3);
        pass.constant(p, 4);
        pass.dispatchGroups(.{ .x = cfg.rows }, .{ .x = 128 });
    }

    pass.memoryBarrier();

    const p_dq = try getPipe(ctx, "nax_mqa_attn_bwd_dq");
    const h_blocks = divCeil(cfg.heads, 16);
    pass.pipeline(p_dq);
    pass.buffer(b.q_h.buffer, b.q_h.offset, 0);
    pass.buffer(b.dy_h.buffer, b.dy_h.offset, 1);
    pass.buffer(b.kv_h.buffer, b.kv_h.offset, 2);
    pass.buffer(b.ckv_h.buffer, b.ckv_h.offset, 3);
    pass.buffer(b.sel.buffer, b.sel.offset, 4);
    pass.buffer(b.lse.buffer, b.lse.offset, 5);
    pass.buffer(b.centers.buffer, b.centers.offset, 6);
    pass.buffer(b.dy_scale.buffer, b.dy_scale.offset, 7);
    pass.buffer(b.dq.buffer, b.dq.offset, 8);
    pass.constant(p, 9);
    pass.dispatchGroups(.{ .x = @as(usize, cfg.rows) * h_blocks }, .{ .x = 128 });

    const p_dkw = try getPipe(ctx, "nax_mqa_attn_bwd_dk_win");
    const seq_k_blocks = divCeil(cfg.seq_len, 32);
    pass.pipeline(p_dkw);
    pass.buffer(b.q_h.buffer, b.q_h.offset, 0);
    pass.buffer(b.dy_h.buffer, b.dy_h.offset, 1);
    pass.buffer(b.kv_h.buffer, b.kv_h.offset, 2);
    pass.buffer(b.lse.buffer, b.lse.offset, 3);
    pass.buffer(b.centers.buffer, b.centers.offset, 4);
    pass.buffer(b.dy_scale.buffer, b.dy_scale.offset, 5);
    pass.buffer(b.g_scale.buffer, b.g_scale.offset, 6);
    pass.buffer(b.dkv.buffer, b.dkv.offset, 7);
    pass.constant(p, 8);
    pass.dispatchGroups(.{ .x = seq_k_blocks, .y = batch_n }, .{ .x = 256 });

    if (has_sparse) {
        const p_dckv = try getPipe(ctx, "nax_mqa_attn_bwd_dckv");
        pass.pipeline(p_dckv);
        pass.buffer(b.q_h.buffer, b.q_h.offset, 0);
        pass.buffer(b.dy_h.buffer, b.dy_h.offset, 1);
        pass.buffer(b.ckv_h.buffer, b.ckv_h.offset, 2);
        pass.buffer(b.lse.buffer, b.lse.offset, 3);
        pass.buffer(b.centers.buffer, b.centers.offset, 4);
        pass.buffer(b.dy_scale.buffer, b.dy_scale.offset, 5);
        pass.buffer(b.g_scale.buffer, b.g_scale.offset, 6);
        pass.buffer(b.block_masks.buffer, b.block_masks.offset, 7);
        pass.buffer(b.dckv.buffer, b.dckv.offset, 8);
        pass.constant(p, 9);
        pass.dispatchGroups(.{ .x = n_blocks, .y = batch_n }, .{ .x = 256 });

        pass.memoryBarrier();

        const p_dups = try getPipe(ctx, "nax_mqa_attn_bwd_dckv_dups");
        pass.pipeline(p_dups);
        pass.buffer(b.q.buffer, b.q.offset, 0);
        pass.buffer(b.dy.buffer, b.dy.offset, 1);
        pass.buffer(b.ckv.buffer, b.ckv.offset, 2);
        pass.buffer(b.lse.buffer, b.lse.offset, 3);
        pass.buffer(b.centers.buffer, b.centers.offset, 4);
        pass.buffer(b.dup_list.buffer, b.dup_list.offset, 5);
        pass.buffer(b.dup_count.buffer, b.dup_count.offset, 6);
        pass.buffer(b.dckv.buffer, b.dckv.offset, 7);
        pass.constant(p, 8);
        pass.dispatchGroups(.{ .x = 1 }, .{ .x = 128 });
    }
}

/// Standalone convenience wrapper running `encodeMqaAttnFwd` on host slices via `ctx.pool`.
pub fn runMqaAttnFwd(ctx: *metal_ctx.Ctx, a: tune_ops.Mqa, y: []f32, lse: []f32) !void {
    const h = a.sink.len;
    if (h == 0 or lse.len % h != 0) return error.ShapeMismatch;
    const rows = lse.len / h;
    if (y.len != a.q.len or a.q.len != rows * h * a.dim) return error.ShapeMismatch;
    const cfg = try MqaConfig.fromMqa(a, rows);
    const sz = mqaFwdScratchSizes(cfg);

    const e_q = try ctx.acquirePooled(a.q.len * @sizeOf(f32));
    defer ctx.releasePooled(e_q);
    const e_kv = try ctx.acquirePooled(a.kv.len * @sizeOf(f32));
    defer ctx.releasePooled(e_kv);
    const e_ckv = try ctx.acquirePooled(@max(a.ckv.len * @sizeOf(f32), 16));
    defer ctx.releasePooled(e_ckv);
    const e_sel = try ctx.acquirePooled(@max(a.sel.len * @sizeOf(i32), 16));
    defer ctx.releasePooled(e_sel);
    const e_sink = try ctx.acquirePooled(a.sink.len * @sizeOf(f32));
    defer ctx.releasePooled(e_sink);
    const e_y = try ctx.acquirePooled(y.len * @sizeOf(f32));
    defer ctx.releasePooled(e_y);
    const e_lse = try ctx.acquirePooled(lse.len * @sizeOf(f32));
    defer ctx.releasePooled(e_lse);
    const e_qh = try ctx.acquirePooled(sz.q_h_bytes);
    defer ctx.releasePooled(e_qh);
    const e_kvh = try ctx.acquirePooled(sz.kv_h_bytes);
    defer ctx.releasePooled(e_kvh);
    const e_ckvh = try ctx.acquirePooled(sz.ckv_h_bytes);
    defer ctx.releasePooled(e_ckvh);

    @memcpy(e_q.buf.bytes()[0 .. a.q.len * @sizeOf(f32)], std.mem.sliceAsBytes(a.q));
    @memcpy(e_kv.buf.bytes()[0 .. a.kv.len * @sizeOf(f32)], std.mem.sliceAsBytes(a.kv));
    if (a.ckv.len > 0) @memcpy(e_ckv.buf.bytes()[0 .. a.ckv.len * @sizeOf(f32)], std.mem.sliceAsBytes(a.ckv));
    if (a.sel.len > 0) @memcpy(e_sel.buf.bytes()[0 .. a.sel.len * @sizeOf(i32)], std.mem.sliceAsBytes(a.sel));
    @memcpy(e_sink.buf.bytes()[0 .. a.sink.len * @sizeOf(f32)], std.mem.sliceAsBytes(a.sink));

    const pass = ctx.begin();
    var committed = false;
    errdefer if (!committed) pass.discard();
    try encodeMqaAttnFwd(ctx, pass, .{
        .q = .{ .buffer = e_q.buf, .offset = 0 },
        .kv = .{ .buffer = e_kv.buf, .offset = 0 },
        .ckv = .{ .buffer = e_ckv.buf, .offset = 0 },
        .sel = .{ .buffer = e_sel.buf, .offset = 0 },
        .sink = .{ .buffer = e_sink.buf, .offset = 0 },
        .y = .{ .buffer = e_y.buf, .offset = 0 },
        .lse = .{ .buffer = e_lse.buf, .offset = 0 },
        .q_h = .{ .buffer = e_qh.buf, .offset = 0 },
        .kv_h = .{ .buffer = e_kvh.buf, .offset = 0 },
        .ckv_h = .{ .buffer = e_ckvh.buf, .offset = 0 },
    }, cfg);
    const cmd = pass.commit();
    committed = true;
    try cmd.wait();

    @memcpy(std.mem.sliceAsBytes(y), e_y.buf.bytes()[0 .. y.len * @sizeOf(f32)]);
    @memcpy(std.mem.sliceAsBytes(lse), e_lse.buf.bytes()[0 .. lse.len * @sizeOf(f32)]);
}

/// Standalone convenience wrapper running `encodeMqaAttnBwd` on host slices via `ctx.pool`.
pub fn runMqaAttnBwd(ctx: *metal_ctx.Ctx, a: tune_ops.Mqa, y: []const f32, dy: []const f32, lse: []const f32, g: tune_ops.MqaGrad) !void {
    const h = a.sink.len;
    if (h == 0 or lse.len % h != 0) return error.ShapeMismatch;
    const rows = lse.len / h;
    if (y.len != a.q.len or dy.len != y.len or g.dq.len != y.len or
        g.dkv.len != a.kv.len or g.dckv.len != a.ckv.len or g.dsink.len != a.sink.len) return error.ShapeMismatch;
    const cfg = try MqaConfig.fromMqa(a, rows);
    const max_dups = try mqaBwdMaxDups(cfg);
    _ = try mqaBwdMaskWords(cfg);
    const sz = mqaBwdScratchSizes(cfg);

    const e_q = try ctx.acquirePooled(a.q.len * @sizeOf(f32));
    defer ctx.releasePooled(e_q);
    const e_kv = try ctx.acquirePooled(a.kv.len * @sizeOf(f32));
    defer ctx.releasePooled(e_kv);
    const e_ckv = try ctx.acquirePooled(@max(a.ckv.len * @sizeOf(f32), 16));
    defer ctx.releasePooled(e_ckv);
    const e_sel = try ctx.acquirePooled(@max(a.sel.len * @sizeOf(i32), 16));
    defer ctx.releasePooled(e_sel);
    const e_sink = try ctx.acquirePooled(a.sink.len * @sizeOf(f32));
    defer ctx.releasePooled(e_sink);
    const e_y = try ctx.acquirePooled(y.len * @sizeOf(f32));
    defer ctx.releasePooled(e_y);
    const e_lse = try ctx.acquirePooled(lse.len * @sizeOf(f32));
    defer ctx.releasePooled(e_lse);
    const e_dy = try ctx.acquirePooled(dy.len * @sizeOf(f32));
    defer ctx.releasePooled(e_dy);
    const e_dq = try ctx.acquirePooled(g.dq.len * @sizeOf(f32));
    defer ctx.releasePooled(e_dq);
    const e_dkv = try ctx.acquirePooled(g.dkv.len * @sizeOf(f32));
    defer ctx.releasePooled(e_dkv);
    const e_dckv = try ctx.acquirePooled(@max(g.dckv.len * @sizeOf(f32), 16));
    defer ctx.releasePooled(e_dckv);
    const e_dsink = try ctx.acquirePooled(g.dsink.len * @sizeOf(f32));
    defer ctx.releasePooled(e_dsink);

    const e_qh = try ctx.acquirePooled(sz.q_h_bytes);
    defer ctx.releasePooled(e_qh);
    const e_dyh = try ctx.acquirePooled(sz.dy_h_bytes);
    defer ctx.releasePooled(e_dyh);
    const e_kvh = try ctx.acquirePooled(sz.kv_h_bytes);
    defer ctx.releasePooled(e_kvh);
    const e_ckvh = try ctx.acquirePooled(sz.ckv_h_bytes);
    defer ctx.releasePooled(e_ckvh);
    const e_ctr = try ctx.acquirePooled(sz.centers_bytes);
    defer ctx.releasePooled(e_ctr);
    const e_dys = try ctx.acquirePooled(sz.dy_scale_bytes);
    defer ctx.releasePooled(e_dys);
    const e_dsp = try ctx.acquirePooled(sz.dsink_partial_bytes);
    defer ctx.releasePooled(e_dsp);
    const e_dbm = try ctx.acquirePooled(sz.dy_block_max_bytes);
    defer ctx.releasePooled(e_dbm);
    const e_gs = try ctx.acquirePooled(sz.g_scale_bytes);
    defer ctx.releasePooled(e_gs);
    const e_bm = try ctx.acquirePooled(sz.block_masks_bytes);
    defer ctx.releasePooled(e_bm);
    const e_dl = try ctx.acquirePooled(sz.dup_list_bytes);
    defer ctx.releasePooled(e_dl);
    const e_dc = try ctx.acquirePooled(sz.dup_count_bytes);
    defer ctx.releasePooled(e_dc);

    @memcpy(e_q.buf.bytes()[0 .. a.q.len * @sizeOf(f32)], std.mem.sliceAsBytes(a.q));
    @memcpy(e_kv.buf.bytes()[0 .. a.kv.len * @sizeOf(f32)], std.mem.sliceAsBytes(a.kv));
    if (a.ckv.len > 0) @memcpy(e_ckv.buf.bytes()[0 .. a.ckv.len * @sizeOf(f32)], std.mem.sliceAsBytes(a.ckv));
    if (a.sel.len > 0) @memcpy(e_sel.buf.bytes()[0 .. a.sel.len * @sizeOf(i32)], std.mem.sliceAsBytes(a.sel));
    @memcpy(e_sink.buf.bytes()[0 .. a.sink.len * @sizeOf(f32)], std.mem.sliceAsBytes(a.sink));
    @memcpy(e_y.buf.bytes()[0 .. y.len * @sizeOf(f32)], std.mem.sliceAsBytes(y));
    @memcpy(e_lse.buf.bytes()[0 .. lse.len * @sizeOf(f32)], std.mem.sliceAsBytes(lse));
    @memcpy(e_dy.buf.bytes()[0 .. dy.len * @sizeOf(f32)], std.mem.sliceAsBytes(dy));
    @memcpy(e_dq.buf.bytes()[0 .. g.dq.len * @sizeOf(f32)], std.mem.sliceAsBytes(g.dq));
    @memcpy(e_dkv.buf.bytes()[0 .. g.dkv.len * @sizeOf(f32)], std.mem.sliceAsBytes(g.dkv));
    if (g.dckv.len > 0) @memcpy(e_dckv.buf.bytes()[0 .. g.dckv.len * @sizeOf(f32)], std.mem.sliceAsBytes(g.dckv));
    @memcpy(e_dsink.buf.bytes()[0 .. g.dsink.len * @sizeOf(f32)], std.mem.sliceAsBytes(g.dsink));

    const pass = ctx.begin();
    var committed = false;
    errdefer if (!committed) pass.discard();
    try encodeMqaAttnBwd(ctx, pass, .{
        .q = .{ .buffer = e_q.buf, .offset = 0 },
        .kv = .{ .buffer = e_kv.buf, .offset = 0 },
        .ckv = .{ .buffer = e_ckv.buf, .offset = 0 },
        .sel = .{ .buffer = e_sel.buf, .offset = 0 },
        .sink = .{ .buffer = e_sink.buf, .offset = 0 },
        .y = .{ .buffer = e_y.buf, .offset = 0 },
        .lse = .{ .buffer = e_lse.buf, .offset = 0 },
        .dy = .{ .buffer = e_dy.buf, .offset = 0 },
        .dq = .{ .buffer = e_dq.buf, .offset = 0 },
        .dkv = .{ .buffer = e_dkv.buf, .offset = 0 },
        .dckv = .{ .buffer = e_dckv.buf, .offset = 0 },
        .dsink = .{ .buffer = e_dsink.buf, .offset = 0 },
        .q_h = .{ .buffer = e_qh.buf, .offset = 0 },
        .dy_h = .{ .buffer = e_dyh.buf, .offset = 0 },
        .kv_h = .{ .buffer = e_kvh.buf, .offset = 0 },
        .ckv_h = .{ .buffer = e_ckvh.buf, .offset = 0 },
        .centers = .{ .buffer = e_ctr.buf, .offset = 0 },
        .dy_scale = .{ .buffer = e_dys.buf, .offset = 0 },
        .dsink_partial = .{ .buffer = e_dsp.buf, .offset = 0 },
        .dy_block_max = .{ .buffer = e_dbm.buf, .offset = 0 },
        .g_scale = .{ .buffer = e_gs.buf, .offset = 0 },
        .block_masks = .{ .buffer = e_bm.buf, .offset = 0 },
        .dup_list = .{ .buffer = e_dl.buf, .offset = 0 },
        .dup_count = .{ .buffer = e_dc.buf, .offset = 0 },
    }, cfg);
    const cmd = pass.commit();
    committed = true;
    try cmd.wait();
    if (cfg.topk > 0 and cfg.n_ckv > 0) {
        const dup_cnt = std.mem.readInt(u32, e_dc.buf.bytes()[0..4], .little);
        if (dup_cnt > max_dups) return error.DuplicateListOverflow;
    }

    @memcpy(std.mem.sliceAsBytes(g.dq), e_dq.buf.bytes()[0 .. g.dq.len * @sizeOf(f32)]);
    @memcpy(std.mem.sliceAsBytes(g.dkv), e_dkv.buf.bytes()[0 .. g.dkv.len * @sizeOf(f32)]);
    if (g.dckv.len > 0) @memcpy(std.mem.sliceAsBytes(g.dckv), e_dckv.buf.bytes()[0 .. g.dckv.len * @sizeOf(f32)]);
    @memcpy(std.mem.sliceAsBytes(g.dsink), e_dsink.buf.bytes()[0 .. g.dsink.len * @sizeOf(f32)]);
}

pub const msl_source: [:0]const u8 = common.common_msl_prelude ++
    \\#include <metal_tensor>
    \\#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
    \\using namespace mpp::tensor_ops;
    \\#define NAX_UNROLL _Pragma("clang loop unroll(full)")
    \\
++ common.pair1_books_msl ++ common.pair1_window_msl ++
    \\struct StqParams {
    \\    uint m, k, n, groups;
    \\    uint it, ot, n_hw, pair_major;
    \\    uint mask, mult, rot, lo, hi;
    \\    float scale;
    \\    uint num_tiles, _pad;
    \\};
    \\
    \\struct TileMapEntry {
    \\    uint slot;
    \\    uint row_off;
    \\};
    \\
    \\struct DenseParams {
    \\    uint m, n, k, groups, add, _pad;
    \\};
    \\
    \\struct MqaParams {
    \\    uint rows, heads, heads_pad, dim, dim_pad;
    \\    uint seq_len, total_kv, n_ckv, n_blocks;
    \\    uint window, topk, row_offset;
    \\    float scale;
    \\    uint max_dups, n_items, _pad;
    \\};
    \\
    \\// Apple10 NAX 16x16 cooperative fragment origin:
    \\// j in 0..3 -> (row = oy, col = ox + j); j in 4..7 -> (row = oy + 8, col = ox + j - 4).
    \\__attribute__((always_inline)) static inline uint2 nax_origin(uint lane) {
    \\    const uint qid = lane >> 2u;
    \\    return uint2(((qid & 2u) | (lane & 1u)) << 2u, (qid & 4u) | ((lane >> 1u) & 3u));
    \\}
    \\
    \\template<typename D>
    \\__attribute__((always_inline)) static inline void nax_zero(thread D& d) {
    \\    NAX_UNROLL for (uint s = 0u; s < 16u; ++s) d[s] = 0.0f;
    \\}
    \\
    \\// Store a 16x32 cooperative accumulator directly to row-major float output (supports arbitrary stride & add).
    \\template<typename D, bool ADD = false>
    \\__attribute__((always_inline)) static inline void nax_store_16x32(
    \\    const thread D& acc,
    \\    device float* y,
    \\    ulong y_stride,
    \\    uint r0,
    \\    uint c0,
    \\    uint m_lim,
    \\    uint n_lim,
    \\    uint2 org,
    \\    float scale = 1.0f)
    \\{
    \\    const uint ry0 = r0 + org.y;
    \\    const uint ry1 = ry0 + 8u;
    \\    const bool v0 = ry0 < m_lim;
    \\    const bool v1 = ry1 < m_lim;
    \\    NAX_UNROLL for (uint ct = 0u; ct < 2u; ++ct) {
    \\        const uint col = c0 + ct * 16u + org.x;
    \\        if (col + 4u <= n_lim) {
    \\            if (v0) {
    \\                device float* dst = y + ulong(ry0) * y_stride + col;
    \\                float4 fv = float4(acc[ct * 8u], acc[ct * 8u + 1u], acc[ct * 8u + 2u], acc[ct * 8u + 3u]) * scale;
    \\                if constexpr (ADD) {
    \\                    if ((y_stride & 3ul) == 0ul && ((reinterpret_cast<ulong>(dst) & 15ul) == 0ul)) *(device float4*)dst += fv;
    \\                    else { dst[0] += fv.x; dst[1] += fv.y; dst[2] += fv.z; dst[3] += fv.w; }
    \\                } else {
    \\                    if ((y_stride & 3ul) == 0ul && ((reinterpret_cast<ulong>(dst) & 15ul) == 0ul)) *(device float4*)dst = fv;
    \\                    else { dst[0] = fv.x; dst[1] = fv.y; dst[2] = fv.z; dst[3] = fv.w; }
    \\                }
    \\            }
    \\            if (v1) {
    \\                device float* dst = y + ulong(ry1) * y_stride + col;
    \\                float4 fv = float4(acc[ct * 8u + 4u], acc[ct * 8u + 5u], acc[ct * 8u + 6u], acc[ct * 8u + 7u]) * scale;
    \\                if constexpr (ADD) {
    \\                    if ((y_stride & 3ul) == 0ul && ((reinterpret_cast<ulong>(dst) & 15ul) == 0ul)) *(device float4*)dst += fv;
    \\                    else { dst[0] += fv.x; dst[1] += fv.y; dst[2] += fv.z; dst[3] += fv.w; }
    \\                } else {
    \\                    if ((y_stride & 3ul) == 0ul && ((reinterpret_cast<ulong>(dst) & 15ul) == 0ul)) *(device float4*)dst = fv;
    \\                    else { dst[0] = fv.x; dst[1] = fv.y; dst[2] = fv.z; dst[3] = fv.w; }
    \\                }
    \\            }
    \\        } else if (col < n_lim) {
    \\            const uint tail = n_lim - col;
    \\            if (v0) {
    \\                device float* dst = y + ulong(ry0) * y_stride + col;
    \\                for (uint j = 0u; j < tail; ++j) {
    \\                    const float v = acc[ct * 8u + j] * scale;
    \\                    dst[j] = ADD ? (dst[j] + v) : v;
    \\                }
    \\            }
    \\            if (v1) {
    \\                device float* dst = y + ulong(ry1) * y_stride + col;
    \\                for (uint j = 0u; j < tail; ++j) {
    \\                    const float v = acc[ct * 8u + 4u + j] * scale;
    \\                    dst[j] = ADD ? (dst[j] + v) : v;
    \\                }
    \\            }
    \\        }
    \\    }
    \\}
    \\
    \\// ─────────────────────────────────────────────────────────────────────────────
    \\// 1. Fused On-The-Fly STQ Decode + Metal 4 NAX GEMM (Alloca=0, Double-Buffered 8KB TG)
    \\// ─────────────────────────────────────────────────────────────────────────────
    \\
    \\template<bool NT, bool PAIR1>
    \\inline void stq_decode_tile_swz(
    \\    device const uint* codes,
    \\    threadgroup half* B_tg,
    \\    uint expert,
    \\    uint tk,
    \\    uint tn,
    \\    uint k_local_tile,
    \\    uint n_local_tile,
    \\    uint sub,
    \\    constant StqParams& p)
    \\{
    \\    const uint i_idx = NT ? tn : tk;
    \\    const uint o_idx = NT ? tk : tn;
    \\    const ulong tile_idx = p.pair_major
    \\        ? ((ulong(expert) * (p.ot >> 1) + (o_idx >> 1)) * p.it + i_idx) * 2ul + (o_idx & 1u)
    \\        : (ulong(expert) * p.it + i_idx) * p.ot + o_idx;
    \\    const uint words = p.n_hw >> 1;
    \\    device const uint* tc = codes + tile_idx * words;
    \\    const half sc = half(p.scale);
    \\    const uint r0_sub = ((sub & 1u) << 3) | ((sub & 12u) >> 1);
    \\    const uint c_hi = (sub & 2u) << 2;
    \\    const uint n_base = n_local_tile * 16u;
    \\    const uint k_base = k_local_tile * 16u;
    \\    NAX_UNROLL for (uint g = 0u; g < 8u; ++g) {
    \\        const uint pair = (g << 4) | sub;
    \\        const uint c = c_hi | g;
    \\        half w0, w1;
    \\        if constexpr (PAIR1) {
    \\            const half2 w = Pair1Window::decode_tile_pair(tc, p.n_hw, pair, p.mult, p.rot, p.lo, p.hi, p.mask, sc);
    \\            w0 = w.x;
    \\            w1 = w.y;
    \\        } else {
    \\            const uint t0 = 2u * pair;
    \\            const uint end0 = ((t0 + 1u) * p.n_hw) >> 4;
    \\            const uint last0 = (end0 - 1u) >> 5;
    \\            const ulong bits0 = (ulong(tc[last0 ? last0 - 1u : words - 1u]) << 32) | tc[last0];
    \\            const uint hash0 = (uint(bits0 >> (32u * (last0 + 1u) - end0)) & p.mask) * p.mult;
    \\            const half2 h0 = as_type<half2>(hash0 & p.lo);
    \\            w0 = (h0.x + h0.y) * sc;
    \\
    \\            const uint end1 = ((t0 + 2u) * p.n_hw) >> 4;
    \\            const uint last1 = (end1 - 1u) >> 5;
    \\            const ulong bits1 = (ulong(tc[last1 ? last1 - 1u : words - 1u]) << 32) | tc[last1];
    \\            const uint hash1 = (uint(bits1 >> (32u * (last1 + 1u) - end1)) & p.mask) * p.mult;
    \\            const half2 h1 = as_type<half2>(hash1 & p.lo);
    \\            w1 = (h1.x + h1.y) * sc;
    \\        }
    \\        if constexpr (!NT) {
    \\            const uint row = n_base + c;
    \\            const uint swz = (row & 7u) << 2u;
    \\            const uint col = (k_base + r0_sub) ^ swz;
    \\            *(threadgroup half2*)(B_tg + row * 32u + col) = half2(w0, w1);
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
    \\// Direct-to-register cooperative 16x32x16 NAX GEMM reading X directly from L1 and decoding STQ
    \\// tiles into double-buffered 8KB conflict-free swizzled B_tg[2][64*32] (1 barrier per 32 K-cols!).
    \\template<uint BM, bool NT, bool PAIR1>
    \\inline void stq_nax_gemm_core(
    \\    device const half* x_base,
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
    \\    constant StqParams& p,
    \\    threadgroup half B_tg[2][64 * 32])
    \\{
    \\    const uint k_tiles = p.k >> 4;
    \\    const uint n_tiles = p.n >> 4;
    \\    const uint tn0 = col0 >> 4;
    \\    const uint2 org = nax_origin(lane);
    \\    const uint sg_m = sg >> 1u;   // 0..1
    \\    const uint sg_n = sg & 1u;    // 0..1 (32 cols each -> BN = 64)
    \\    const uint my_c0 = col0 + sg_n * 32u;
    \\    const uint my_r0 = row0 + sg_m * (BM >> 1u);
    \\
    \\    constexpr auto desc = matmul2d_descriptor(
    \\        16, 32, 16, false, true, true,
    \\        matmul2d_descriptor::mode::multiply_accumulate);
    \\    matmul2d<desc, execution_simdgroup> op;
    \\    auto left = op.get_left_input_cooperative_tensor<half, half, float>();
    \\    auto right = op.get_right_input_cooperative_tensor<half, half, float>();
    \\    auto acc0 = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    \\    auto acc1 = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    \\    nax_zero(acc0);
    \\    if constexpr (BM == 64u) nax_zero(acc1);
    \\
    \\    const uint tile_idx = tid >> 4u;  // 0..7 -> 2 K-tiles x 4 N-tiles
    \\    const uint sub = tid & 15u;
    \\    const uint t_n = tile_idx & 3u;
    \\    const uint t_k = tile_idx >> 2u;
    \\    const bool n_in = (tn0 + t_n) < n_tiles;
    \\
    \\    const uint last_m = m_total - 1u;
    \\    const device half* xp0 = x_base + ulong(min(my_r0 + org.y, last_m)) * x_stride + org.x;
    \\    const device half* xp1 = x_base + ulong(min(my_r0 + org.y + 8u, last_m)) * x_stride + org.x;
    \\    const device half* xp2 = (BM == 64u) ? (x_base + ulong(min(my_r0 + 16u + org.y, last_m)) * x_stride + org.x) : xp0;
    \\    const device half* xp3 = (BM == 64u) ? (x_base + ulong(min(my_r0 + 16u + org.y + 8u, last_m)) * x_stride + org.x) : xp1;
    \\
    \\    const uint b_r0 = sg_n * 32u + org.y;
    \\    const uint b_r1 = b_r0 + 8u;
    \\    const uint b_r2 = b_r0 + 16u;
    \\    const uint b_r3 = b_r0 + 24u;
    \\    const uint swz = (org.y & 7u) << 2u; // identical for b_r0, b_r1, b_r2, b_r3!
    \\
    \\    uint buf = 0u;
    \\    for (uint tk0 = 0u; tk0 < k_tiles; tk0 += 2u) {
    \\        threadgroup half* bcur = B_tg[buf];
    \\        if (n_in && (tk0 + t_k < k_tiles)) {
    \\            stq_decode_tile_swz<NT, PAIR1>(codes, bcur, expert, tk0 + t_k, tn0 + t_n, t_k, t_n, sub, p);
    \\        } else {
    \\            const uint nb = t_n * 16u;
    \\            const uint kb = t_k * 16u;
    \\            for (uint r = 0u; r < 16u; ++r) {
    \\                const uint row = nb + r;
    \\                bcur[row * 32u + ((kb + sub) ^ ((row & 7u) << 2u))] = half(0.0h);
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        // Step 0: k_sub = 0 (tk0)
    \\        {
    \\            const uint col_s = org.x ^ swz;
    \\            const half4 r0 = *(const threadgroup half4*)(bcur + b_r0 * 32u + col_s);
    \\            const half4 r1 = *(const threadgroup half4*)(bcur + b_r1 * 32u + col_s);
    \\            const half4 r2 = *(const threadgroup half4*)(bcur + b_r2 * 32u + col_s);
    \\            const half4 r3 = *(const threadgroup half4*)(bcur + b_r3 * 32u + col_s);
    \\            NAX_UNROLL for (uint c = 0u; c < 4u; ++c) {
    \\                right[c] = r0[c]; right[4u + c] = r1[c];
    \\                right[8u + c] = r2[c]; right[12u + c] = r3[c];
    \\            }
    \\            const uint k0 = tk0 << 4u;
    \\            const half4 a0 = *(const device half4*)(xp0 + k0);
    \\            const half4 a1 = *(const device half4*)(xp1 + k0);
    \\            NAX_UNROLL for (uint c = 0u; c < 4u; ++c) { left[c] = a0[c]; left[4u + c] = a1[c]; }
    \\            op.run(left, right, acc0);
    \\            if constexpr (BM == 64u) {
    \\                const half4 a2 = *(const device half4*)(xp2 + k0);
    \\                const half4 a3 = *(const device half4*)(xp3 + k0);
    \\                NAX_UNROLL for (uint c = 0u; c < 4u; ++c) { left[c] = a2[c]; left[4u + c] = a3[c]; }
    \\                op.run(left, right, acc1);
    \\            }
    \\        }
    \\        // Step 1: k_sub = 1 (tk0 + 1)
    \\        if (tk0 + 1u < k_tiles) {
    \\            const uint col_s = (16u + org.x) ^ swz;
    \\            const half4 r0 = *(const threadgroup half4*)(bcur + b_r0 * 32u + col_s);
    \\            const half4 r1 = *(const threadgroup half4*)(bcur + b_r1 * 32u + col_s);
    \\            const half4 r2 = *(const threadgroup half4*)(bcur + b_r2 * 32u + col_s);
    \\            const half4 r3 = *(const threadgroup half4*)(bcur + b_r3 * 32u + col_s);
    \\            NAX_UNROLL for (uint c = 0u; c < 4u; ++c) {
    \\                right[c] = r0[c]; right[4u + c] = r1[c];
    \\                right[8u + c] = r2[c]; right[12u + c] = r3[c];
    \\            }
    \\            const uint k1 = (tk0 + 1u) << 4u;
    \\            const half4 a0 = *(const device half4*)(xp0 + k1);
    \\            const half4 a1 = *(const device half4*)(xp1 + k1);
    \\            NAX_UNROLL for (uint c = 0u; c < 4u; ++c) { left[c] = a0[c]; left[4u + c] = a1[c]; }
    \\            op.run(left, right, acc0);
    \\            if constexpr (BM == 64u) {
    \\                const half4 a2 = *(const device half4*)(xp2 + k1);
    \\                const half4 a3 = *(const device half4*)(xp3 + k1);
    \\                NAX_UNROLL for (uint c = 0u; c < 4u; ++c) { left[c] = a2[c]; left[4u + c] = a3[c]; }
    \\                op.run(left, right, acc1);
    \\            }
    \\        }
    \\        buf ^= 1u;
    \\    }
    \\
    \\    nax_store_16x32<decltype(acc0), false>(acc0, y_base, y_stride, my_r0, my_c0, m_total, p.n, org);
    \\    if constexpr (BM == 64u) {
    \\        nax_store_16x32<decltype(acc1), false>(acc1, y_base, y_stride, my_r0 + 16u, my_c0, m_total, p.n, org);
    \\    }
    \\}
    \\
    \\template<bool NT, bool PAIR1>
    \\inline void run_stq_linear(
    \\    device const half* x, device const uint* codes, device float* y,
    \\    constant StqParams& p, uint3 tg_pos, uint tid, uint sg, uint lane,
    \\    threadgroup half B_tg[2][64 * 32])
    \\{
    \\    const uint g = tg_pos.z;
    \\    const uint row0 = tg_pos.y * 64u;
    \\    const uint col0 = tg_pos.x * 64u;
    \\    if (row0 >= p.m || col0 >= p.n) return;
    \\    stq_nax_gemm_core<64, NT, PAIR1>(
    \\        x + ulong(g) * p.k, codes, y + ulong(g) * p.n,
    \\        g, p.m, row0, col0, ulong(p.groups) * p.k, ulong(p.groups) * p.n,
    \\        tid, sg, lane, p, B_tg);
    \\}
    \\
    \\template<uint BM, bool NT, bool PAIR1>
    \\inline void run_stq_ragged(
    \\    device const half* x, device const uint* codes,
    \\    device const uint* expert_ids, device const uint* seg_starts,
    \\    device const TileMapEntry* tile_map, device float* y,
    \\    constant StqParams& p, uint3 tg_pos, uint tid, uint sg, uint lane,
    \\    threadgroup half B_tg[2][64 * 32])
    \\{
    \\    if (tg_pos.y >= p.num_tiles) return;
    \\    const TileMapEntry tm = tile_map[tg_pos.y];
    \\    const uint start = seg_starts[tm.slot];
    \\    const uint cnt = seg_starts[tm.slot + 1u] - start;
    \\    const uint col0 = tg_pos.x * 64u;
    \\    if (tm.row_off >= cnt || col0 >= p.n) return;
    \\    const uint eid = expert_ids[tm.slot];
    \\    stq_nax_gemm_core<BM, NT, PAIR1>(
    \\        x + ulong(start) * p.k, codes, y + ulong(start) * p.n,
    \\        eid, cnt, tm.row_off, col0, ulong(p.k), ulong(p.n),
    \\        tid, sg, lane, p, B_tg);
    \\}
    \\
    \\#define LINEAR_ARGS \
    \\    device const half* x [[buffer(0)]], device const uint* codes [[buffer(1)]], device float* y [[buffer(2)]], \
    \\    constant StqParams& p [[buffer(3)]], uint3 tg_pos [[threadgroup_position_in_grid]], \
    \\    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
    \\
    \\kernel void nax_stq_linear_f16_pair1(LINEAR_ARGS) { threadgroup half B_tg[2][64 * 32]; run_stq_linear<false, true>(x, codes, y, p, tg_pos, tid, sg, lane, B_tg); }
    \\kernel void nax_stq_linear_f16_spec1(LINEAR_ARGS) { threadgroup half B_tg[2][64 * 32]; run_stq_linear<false, false>(x, codes, y, p, tg_pos, tid, sg, lane, B_tg); }
    \\kernel void nax_stq_linear_f16_nt_pair1(LINEAR_ARGS) { threadgroup half B_tg[2][64 * 32]; run_stq_linear<true, true>(x, codes, y, p, tg_pos, tid, sg, lane, B_tg); }
    \\kernel void nax_stq_linear_f16_nt_spec1(LINEAR_ARGS) { threadgroup half B_tg[2][64 * 32]; run_stq_linear<true, false>(x, codes, y, p, tg_pos, tid, sg, lane, B_tg); }
    \\
    \\#define RAGGED_ARGS \
    \\    device const half* x [[buffer(0)]], device const uint* codes [[buffer(1)]], \
    \\    device const uint* expert_ids [[buffer(2)]], device const uint* seg_starts [[buffer(3)]], \
    \\    device const TileMapEntry* tile_map [[buffer(4)]], device float* y [[buffer(5)]], \
    \\    constant StqParams& p [[buffer(6)]], uint3 tg_pos [[threadgroup_position_in_grid]], \
    \\    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]
    \\
    \\kernel void nax_stq_ragged_f16_64_pair1(RAGGED_ARGS) { threadgroup half B_tg[2][64 * 32]; run_stq_ragged<64, false, true>(x, codes, expert_ids, seg_starts, tile_map, y, p, tg_pos, tid, sg, lane, B_tg); }
    \\kernel void nax_stq_ragged_f16_64_spec1(RAGGED_ARGS) { threadgroup half B_tg[2][64 * 32]; run_stq_ragged<64, false, false>(x, codes, expert_ids, seg_starts, tile_map, y, p, tg_pos, tid, sg, lane, B_tg); }
    \\kernel void nax_stq_ragged_f16_64_nt_pair1(RAGGED_ARGS) { threadgroup half B_tg[2][64 * 32]; run_stq_ragged<64, true, true>(x, codes, expert_ids, seg_starts, tile_map, y, p, tg_pos, tid, sg, lane, B_tg); }
    \\kernel void nax_stq_ragged_f16_64_nt_spec1(RAGGED_ARGS) { threadgroup half B_tg[2][64 * 32]; run_stq_ragged<64, true, false>(x, codes, expert_ids, seg_starts, tile_map, y, p, tg_pos, tid, sg, lane, B_tg); }
    \\kernel void nax_stq_ragged_f16_32_pair1(RAGGED_ARGS) { threadgroup half B_tg[2][64 * 32]; run_stq_ragged<32, false, true>(x, codes, expert_ids, seg_starts, tile_map, y, p, tg_pos, tid, sg, lane, B_tg); }
    \\kernel void nax_stq_ragged_f16_32_spec1(RAGGED_ARGS) { threadgroup half B_tg[2][64 * 32]; run_stq_ragged<32, false, false>(x, codes, expert_ids, seg_starts, tile_map, y, p, tg_pos, tid, sg, lane, B_tg); }
    \\kernel void nax_stq_ragged_f16_32_nt_pair1(RAGGED_ARGS) { threadgroup half B_tg[2][64 * 32]; run_stq_ragged<32, true, true>(x, codes, expert_ids, seg_starts, tile_map, y, p, tg_pos, tid, sg, lane, B_tg); }
    \\kernel void nax_stq_ragged_f16_32_nt_spec1(RAGGED_ARGS) { threadgroup half B_tg[2][64 * 32]; run_stq_ragged<32, true, false>(x, codes, expert_ids, seg_starts, tile_map, y, p, tg_pos, tid, sg, lane, B_tg); }
    \\
    \\// ─────────────────────────────────────────────────────────────────────────────
    \\// 2. Zero-TG, Zero-Barrier, Alloca=0 Dense BF16 (NT) & Cached F16 NAX GEMMs (128x64)
    \\// Each SG owns 64 rows (4x16) x 32 cols -> 4x weight reuse per SG (8x per TG),
    \\// halving 1.32GB vocab-head DRAM weight reads while keeping EstRegs in MED tier!
    \\// ─────────────────────────────────────────────────────────────────────────────
    \\
    \\kernel void nax_dense_bf16_nt(
    \\    device const float* x [[buffer(0)]],
    \\    device const bfloat* w [[buffer(1)]],
    \\    device float* y [[buffer(2)]],
    \\    constant DenseParams& p [[buffer(3)]],
    \\    uint3 tg_pos [[threadgroup_position_in_grid]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]])
    \\{
    \\    const uint sg_m = sg >> 1u;  // 0..1 -> 64 rows each (BM = 128)
    \\    const uint sg_n = sg & 1u;   // 0..1 -> 32 cols each (BN = 64)
    \\    const uint r0 = tg_pos.x * 128u + sg_m * 64u;
    \\    const uint c0 = tg_pos.y * 64u + sg_n * 32u;
    \\    if (r0 >= p.m || c0 >= p.n) return;
    \\
    \\    const uint2 org = nax_origin(lane);
    \\    constexpr auto desc = matmul2d_descriptor(
    \\        16, 32, 16, false, true, true,
    \\        matmul2d_descriptor::mode::multiply_accumulate);
    \\    matmul2d<desc, execution_simdgroup> op;
    \\    auto left = op.get_left_input_cooperative_tensor<bfloat, bfloat, float>();
    \\    auto right = op.get_right_input_cooperative_tensor<bfloat, bfloat, float>();
    \\    auto acc0 = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    \\    auto acc1 = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    \\    auto acc2 = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    \\    auto acc3 = op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    \\    nax_zero(acc0); nax_zero(acc1); nax_zero(acc2); nax_zero(acc3);
    \\
    \\    const bool fast_k = (p.k & 15u) == 0u;
    \\    const uint last_m = p.m - 1u;
    \\    const uint last_n = p.n - 1u;
    \\    const bool has_r1 = (r0 + 16u) < p.m;
    \\    const bool has_r2 = (r0 + 32u) < p.m;
    \\    const bool has_r3 = (r0 + 48u) < p.m;
    \\
    \\    if (fast_k) {
    \\        const device bfloat* wr0 = w + ulong(min(c0 + org.y, last_n)) * p.k + org.x;
    \\        const device bfloat* wr1 = w + ulong(min(c0 + org.y + 8u, last_n)) * p.k + org.x;
    \\        const device bfloat* wr2 = w + ulong(min(c0 + 16u + org.y, last_n)) * p.k + org.x;
    \\        const device bfloat* wr3 = w + ulong(min(c0 + 16u + org.y + 8u, last_n)) * p.k + org.x;
    \\        const device float* x0a = x + ulong(min(r0 + org.y, last_m)) * p.k + org.x;
    \\        const device float* x0b = x + ulong(min(r0 + org.y + 8u, last_m)) * p.k + org.x;
    \\        const device float* x1a = x + ulong(min(r0 + 16u + org.y, last_m)) * p.k + org.x;
    \\        const device float* x1b = x + ulong(min(r0 + 16u + org.y + 8u, last_m)) * p.k + org.x;
    \\        const device float* x2a = x + ulong(min(r0 + 32u + org.y, last_m)) * p.k + org.x;
    \\        const device float* x2b = x + ulong(min(r0 + 32u + org.y + 8u, last_m)) * p.k + org.x;
    \\        const device float* x3a = x + ulong(min(r0 + 48u + org.y, last_m)) * p.k + org.x;
    \\        const device float* x3b = x + ulong(min(r0 + 48u + org.y + 8u, last_m)) * p.k + org.x;
    \\        for (uint k0 = 0u; k0 < p.k; k0 += 16u) {
    \\            const vec<bfloat, 4> b0 = *(const device vec<bfloat, 4>*)(wr0 + k0);
    \\            const vec<bfloat, 4> b1 = *(const device vec<bfloat, 4>*)(wr1 + k0);
    \\            const vec<bfloat, 4> b2 = *(const device vec<bfloat, 4>*)(wr2 + k0);
    \\            const vec<bfloat, 4> b3 = *(const device vec<bfloat, 4>*)(wr3 + k0);
    \\            const float4 f0a = *(const device float4*)(x0a + k0);
    \\            const float4 f0b = *(const device float4*)(x0b + k0);
    \\            const float4 f1a = *(const device float4*)(x1a + k0);
    \\            const float4 f1b = *(const device float4*)(x1b + k0);
    \\            NAX_UNROLL for (uint j = 0u; j < 4u; ++j) {
    \\                right[j] = b0[j]; right[4u + j] = b1[j]; right[8u + j] = b2[j]; right[12u + j] = b3[j];
    \\                left[j] = bfloat(f0a[j]); left[4u + j] = bfloat(f0b[j]);
    \\            }
    \\            op.run(left, right, acc0);
    \\            const float4 f2a = *(const device float4*)(x2a + k0);
    \\            const float4 f2b = *(const device float4*)(x2b + k0);
    \\            NAX_UNROLL for (uint j = 0u; j < 4u; ++j) { left[j] = bfloat(f1a[j]); left[4u + j] = bfloat(f1b[j]); }
    \\            op.run(left, right, acc1);
    \\            const float4 f3a = *(const device float4*)(x3a + k0);
    \\            const float4 f3b = *(const device float4*)(x3b + k0);
    \\            NAX_UNROLL for (uint j = 0u; j < 4u; ++j) { left[j] = bfloat(f2a[j]); left[4u + j] = bfloat(f2b[j]); }
    \\            op.run(left, right, acc2);
    \\            NAX_UNROLL for (uint j = 0u; j < 4u; ++j) { left[j] = bfloat(f3a[j]); left[4u + j] = bfloat(f3b[j]); }
    \\            op.run(left, right, acc3);
    \\        }
    \\    } else {
    \\        for (uint k0 = 0u; k0 < p.k; k0 += 16u) {
    \\            NAX_UNROLL for (uint j = 0u; j < 4u; ++j) {
    \\                const uint kk = k0 + org.x + j;
    \\                const bool vk = kk < p.k;
    \\                right[j] = (vk && c0 + org.y < p.n) ? w[ulong(c0 + org.y) * p.k + kk] : bfloat(0.0f);
    \\                right[4u + j] = (vk && c0 + org.y + 8u < p.n) ? w[ulong(c0 + org.y + 8u) * p.k + kk] : bfloat(0.0f);
    \\                right[8u + j] = (vk && c0 + 16u + org.y < p.n) ? w[ulong(c0 + 16u + org.y) * p.k + kk] : bfloat(0.0f);
    \\                right[12u + j] = (vk && c0 + 24u + org.y < p.n) ? w[ulong(c0 + 24u + org.y) * p.k + kk] : bfloat(0.0f);
    \\                left[j] = (vk && r0 + org.y < p.m) ? bfloat(x[ulong(r0 + org.y) * p.k + kk]) : bfloat(0.0f);
    \\                left[4u + j] = (vk && r0 + org.y + 8u < p.m) ? bfloat(x[ulong(r0 + org.y + 8u) * p.k + kk]) : bfloat(0.0f);
    \\            }
    \\            op.run(left, right, acc0);
    \\            if (has_r1) {
    \\                NAX_UNROLL for (uint j = 0u; j < 4u; ++j) {
    \\                    const uint kk = k0 + org.x + j;
    \\                    const bool vk = kk < p.k;
    \\                    left[j] = (vk && r0 + 16u + org.y < p.m) ? bfloat(x[ulong(r0 + 16u + org.y) * p.k + kk]) : bfloat(0.0f);
    \\                    left[4u + j] = (vk && r0 + 24u + org.y < p.m) ? bfloat(x[ulong(r0 + 24u + org.y) * p.k + kk]) : bfloat(0.0f);
    \\                }
    \\                op.run(left, right, acc1);
    \\            }
    \\            if (has_r2) {
    \\                NAX_UNROLL for (uint j = 0u; j < 4u; ++j) {
    \\                    const uint kk = k0 + org.x + j;
    \\                    const bool vk = kk < p.k;
    \\                    left[j] = (vk && r0 + 32u + org.y < p.m) ? bfloat(x[ulong(r0 + 32u + org.y) * p.k + kk]) : bfloat(0.0f);
    \\                    left[4u + j] = (vk && r0 + 40u + org.y < p.m) ? bfloat(x[ulong(r0 + 40u + org.y) * p.k + kk]) : bfloat(0.0f);
    \\                }
    \\                op.run(left, right, acc2);
    \\            }
    \\            if (has_r3) {
    \\                NAX_UNROLL for (uint j = 0u; j < 4u; ++j) {
    \\                    const uint kk = k0 + org.x + j;
    \\                    const bool vk = kk < p.k;
    \\                    left[j] = (vk && r0 + 48u + org.y < p.m) ? bfloat(x[ulong(r0 + 48u + org.y) * p.k + kk]) : bfloat(0.0f);
    \\                    left[4u + j] = (vk && r0 + 56u + org.y < p.m) ? bfloat(x[ulong(r0 + 56u + org.y) * p.k + kk]) : bfloat(0.0f);
    \\                }
    \\                op.run(left, right, acc3);
    \\            }
    \\        }
    \\    }
    \\
    \\    if (p.add != 0u) {
    \\        nax_store_16x32<decltype(acc0), true>(acc0, y, p.n, r0, c0, p.m, p.n, org);
    \\        if (has_r1) nax_store_16x32<decltype(acc1), true>(acc1, y, p.n, r0 + 16u, c0, p.m, p.n, org);
    \\        if (has_r2) nax_store_16x32<decltype(acc2), true>(acc2, y, p.n, r0 + 32u, c0, p.m, p.n, org);
    \\        if (has_r3) nax_store_16x32<decltype(acc3), true>(acc3, y, p.n, r0 + 48u, c0, p.m, p.n, org);
    \\    } else {
    \\        nax_store_16x32<decltype(acc0), false>(acc0, y, p.n, r0, c0, p.m, p.n, org);
    \\        if (has_r1) nax_store_16x32<decltype(acc1), false>(acc1, y, p.n, r0 + 16u, c0, p.m, p.n, org);
    \\        if (has_r2) nax_store_16x32<decltype(acc2), false>(acc2, y, p.n, r0 + 32u, c0, p.m, p.n, org);
    \\        if (has_r3) nax_store_16x32<decltype(acc3), false>(acc3, y, p.n, r0 + 48u, c0, p.m, p.n, org);
    \\    }
    \\}
    \\
    \\template<bool NT>
    \\inline void run_linear_f16_coop(
    \\    device const half* x,
    \\    device const half* a,
    \\    device float* y,
    \\    constant DenseParams& p,
    \\    uint3 tg_pos,
    \\    uint sg,
    \\    uint lane)
    \\{
    \\    const uint g = tg_pos.z;
    \\    const uint sg_m = sg >> 1u;  // 0..1 -> 64 rows each (BM = 128)
    \\    const uint sg_n = sg & 1u;   // 0..1 -> 32 cols each (BN = 64)
    \\    const uint r0 = tg_pos.x * 128u + sg_m * 64u;
    \\    const uint c0 = tg_pos.y * 64u + sg_n * 32u;
    \\    if (r0 >= p.m || c0 >= p.n) return;
    \\
    \\    device const half* xb = x + ulong(g) * p.k;
    \\    device const half* ab = a + ulong(g) * p.k * p.n;
    \\    device float* yb = y + ulong(g) * p.n;
    \\    const ulong x_stride = ulong(p.groups) * p.k;
    \\    const ulong y_stride = ulong(p.groups) * p.n;
    \\
    \\    const uint2 org = nax_origin(lane);
    \\    constexpr auto desc = matmul2d_descriptor(
    \\        16, 32, 16, false, NT, true,
    \\        matmul2d_descriptor::mode::multiply_accumulate);
    \\    matmul2d<desc, execution_simdgroup> op;
    \\    auto left = op.template get_left_input_cooperative_tensor<half, half, float>();
    \\    auto right = op.template get_right_input_cooperative_tensor<half, half, float>();
    \\    auto acc0 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    \\    auto acc1 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    \\    auto acc2 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    \\    auto acc3 = op.template get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(left)>, metal::remove_addrspace_t<decltype(right)>, float>();
    \\    nax_zero(acc0); nax_zero(acc1); nax_zero(acc2); nax_zero(acc3);
    \\
    \\    const bool has_r1 = (r0 + 16u) < p.m;
    \\    const bool has_r2 = (r0 + 32u) < p.m;
    \\    const bool has_r3 = (r0 + 48u) < p.m;
    \\    const bool fast_path = ((p.k & 15u) == 0u) && (NT || ((p.n & 3u) == 0u && (c0 + 32u <= p.n)));
    \\
    \\    if (fast_path) {
    \\        const uint last_m = p.m - 1u;
    \\        const uint last_n = p.n - 1u;
    \\        const device half* x0a = xb + ulong(min(r0 + org.y, last_m)) * x_stride + org.x;
    \\        const device half* x0b = xb + ulong(min(r0 + org.y + 8u, last_m)) * x_stride + org.x;
    \\        const device half* x1a = xb + ulong(min(r0 + 16u + org.y, last_m)) * x_stride + org.x;
    \\        const device half* x1b = xb + ulong(min(r0 + 16u + org.y + 8u, last_m)) * x_stride + org.x;
    \\        const device half* x2a = xb + ulong(min(r0 + 32u + org.y, last_m)) * x_stride + org.x;
    \\        const device half* x2b = xb + ulong(min(r0 + 32u + org.y + 8u, last_m)) * x_stride + org.x;
    \\        const device half* x3a = xb + ulong(min(r0 + 48u + org.y, last_m)) * x_stride + org.x;
    \\        const device half* x3b = xb + ulong(min(r0 + 48u + org.y + 8u, last_m)) * x_stride + org.x;
    \\        if constexpr (NT) {
    \\            const device half* wr0 = ab + ulong(min(c0 + org.y, last_n)) * p.k + org.x;
    \\            const device half* wr1 = ab + ulong(min(c0 + org.y + 8u, last_n)) * p.k + org.x;
    \\            const device half* wr2 = ab + ulong(min(c0 + 16u + org.y, last_n)) * p.k + org.x;
    \\            const device half* wr3 = ab + ulong(min(c0 + 16u + org.y + 8u, last_n)) * p.k + org.x;
    \\            for (uint k0 = 0u; k0 < p.k; k0 += 16u) {
    \\                const half4 b0 = *(const device half4*)(wr0 + k0);
    \\                const half4 b1 = *(const device half4*)(wr1 + k0);
    \\                const half4 b2 = *(const device half4*)(wr2 + k0);
    \\                const half4 b3 = *(const device half4*)(wr3 + k0);
    \\                const half4 a0a = *(const device half4*)(x0a + k0);
    \\                const half4 a0b = *(const device half4*)(x0b + k0);
    \\                const half4 a1a = *(const device half4*)(x1a + k0);
    \\                const half4 a1b = *(const device half4*)(x1b + k0);
    \\                NAX_UNROLL for (uint j = 0u; j < 4u; ++j) {
    \\                    right[j] = b0[j]; right[4u + j] = b1[j]; right[8u + j] = b2[j]; right[12u + j] = b3[j];
    \\                    left[j] = a0a[j]; left[4u + j] = a0b[j];
    \\                }
    \\                op.run(left, right, acc0);
    \\                const half4 a2a = *(const device half4*)(x2a + k0);
    \\                const half4 a2b = *(const device half4*)(x2b + k0);
    \\                NAX_UNROLL for (uint j = 0u; j < 4u; ++j) { left[j] = a1a[j]; left[4u + j] = a1b[j]; }
    \\                op.run(left, right, acc1);
    \\                const half4 a3a = *(const device half4*)(x3a + k0);
    \\                const half4 a3b = *(const device half4*)(x3b + k0);
    \\                NAX_UNROLL for (uint j = 0u; j < 4u; ++j) { left[j] = a2a[j]; left[4u + j] = a2b[j]; }
    \\                op.run(left, right, acc2);
    \\                NAX_UNROLL for (uint j = 0u; j < 4u; ++j) { left[j] = a3a[j]; left[4u + j] = a3b[j]; }
    \\                op.run(left, right, acc3);
    \\            }
    \\        } else {
    \\            const device half* bp0 = ab + ulong(org.y) * p.n + c0 + org.x;
    \\            const device half* bp1 = ab + ulong(org.y + 8u) * p.n + c0 + org.x;
    \\            for (uint k0 = 0u; k0 < p.k; k0 += 16u) {
    \\                const ulong koff = ulong(k0) * p.n;
    \\                const half4 b0 = *(const device half4*)(bp0 + koff);
    \\                const half4 b1 = *(const device half4*)(bp1 + koff);
    \\                const half4 b2 = *(const device half4*)(bp0 + koff + 16u);
    \\                const half4 b3 = *(const device half4*)(bp1 + koff + 16u);
    \\                const half4 a0a = *(const device half4*)(x0a + k0);
    \\                const half4 a0b = *(const device half4*)(x0b + k0);
    \\                const half4 a1a = *(const device half4*)(x1a + k0);
    \\                const half4 a1b = *(const device half4*)(x1b + k0);
    \\                NAX_UNROLL for (uint j = 0u; j < 4u; ++j) {
    \\                    right[j] = b0[j]; right[4u + j] = b1[j]; right[8u + j] = b2[j]; right[12u + j] = b3[j];
    \\                    left[j] = a0a[j]; left[4u + j] = a0b[j];
    \\                }
    \\                op.run(left, right, acc0);
    \\                const half4 a2a = *(const device half4*)(x2a + k0);
    \\                const half4 a2b = *(const device half4*)(x2b + k0);
    \\                NAX_UNROLL for (uint j = 0u; j < 4u; ++j) { left[j] = a1a[j]; left[4u + j] = a1b[j]; }
    \\                op.run(left, right, acc1);
    \\                const half4 a3a = *(const device half4*)(x3a + k0);
    \\                const half4 a3b = *(const device half4*)(x3b + k0);
    \\                NAX_UNROLL for (uint j = 0u; j < 4u; ++j) { left[j] = a2a[j]; left[4u + j] = a2b[j]; }
    \\                op.run(left, right, acc2);
    \\                NAX_UNROLL for (uint j = 0u; j < 4u; ++j) { left[j] = a3a[j]; left[4u + j] = a3b[j]; }
    \\                op.run(left, right, acc3);
    \\            }
    \\        }
    \\    } else {
    \\        for (uint k0 = 0u; k0 < p.k; k0 += 16u) {
    \\            NAX_UNROLL for (uint j = 0u; j < 4u; ++j) {
    \\                const uint kk = k0 + org.x + j;
    \\                const bool vk = kk < p.k;
    \\                if constexpr (NT) {
    \\                    right[j] = (vk && c0 + org.y < p.n) ? ab[ulong(c0 + org.y) * p.k + kk] : half(0.0h);
    \\                    right[4u + j] = (vk && c0 + org.y + 8u < p.n) ? ab[ulong(c0 + org.y + 8u) * p.k + kk] : half(0.0h);
    \\                    right[8u + j] = (vk && c0 + 16u + org.y < p.n) ? ab[ulong(c0 + 16u + org.y) * p.k + kk] : half(0.0h);
    \\                    right[12u + j] = (vk && c0 + 24u + org.y < p.n) ? ab[ulong(c0 + 24u + org.y) * p.k + kk] : half(0.0h);
    \\                } else {
    \\                    const uint ky0 = k0 + org.y;
    \\                    const uint ky1 = ky0 + 8u;
    \\                    const uint cc0 = c0 + org.x + j;
    \\                    right[j] = (ky0 < p.k && cc0 < p.n) ? ab[ulong(ky0) * p.n + cc0] : half(0.0h);
    \\                    right[4u + j] = (ky1 < p.k && cc0 < p.n) ? ab[ulong(ky1) * p.n + cc0] : half(0.0h);
    \\                    right[8u + j] = (ky0 < p.k && cc0 + 16u < p.n) ? ab[ulong(ky0) * p.n + cc0 + 16u] : half(0.0h);
    \\                    right[12u + j] = (ky1 < p.k && cc0 + 16u < p.n) ? ab[ulong(ky1) * p.n + cc0 + 16u] : half(0.0h);
    \\                }
    \\                left[j] = (vk && r0 + org.y < p.m) ? xb[ulong(r0 + org.y) * x_stride + kk] : half(0.0h);
    \\                left[4u + j] = (vk && r0 + org.y + 8u < p.m) ? xb[ulong(r0 + org.y + 8u) * x_stride + kk] : half(0.0h);
    \\            }
    \\            op.run(left, right, acc0);
    \\            if (has_r1) {
    \\                NAX_UNROLL for (uint j = 0u; j < 4u; ++j) {
    \\                    const uint kk = k0 + org.x + j;
    \\                    const bool vk = kk < p.k;
    \\                    left[j] = (vk && r0 + 16u + org.y < p.m) ? xb[ulong(r0 + 16u + org.y) * x_stride + kk] : half(0.0h);
    \\                    left[4u + j] = (vk && r0 + 24u + org.y < p.m) ? xb[ulong(r0 + 24u + org.y) * x_stride + kk] : half(0.0h);
    \\                }
    \\                op.run(left, right, acc1);
    \\            }
    \\            if (has_r2) {
    \\                NAX_UNROLL for (uint j = 0u; j < 4u; ++j) {
    \\                    const uint kk = k0 + org.x + j;
    \\                    const bool vk = kk < p.k;
    \\                    left[j] = (vk && r0 + 32u + org.y < p.m) ? xb[ulong(r0 + 32u + org.y) * x_stride + kk] : half(0.0h);
    \\                    left[4u + j] = (vk && r0 + 40u + org.y < p.m) ? xb[ulong(r0 + 40u + org.y) * x_stride + kk] : half(0.0h);
    \\                }
    \\                op.run(left, right, acc2);
    \\            }
    \\            if (has_r3) {
    \\                NAX_UNROLL for (uint j = 0u; j < 4u; ++j) {
    \\                    const uint kk = k0 + org.x + j;
    \\                    const bool vk = kk < p.k;
    \\                    left[j] = (vk && r0 + 48u + org.y < p.m) ? xb[ulong(r0 + 48u + org.y) * x_stride + kk] : half(0.0h);
    \\                    left[4u + j] = (vk && r0 + 56u + org.y < p.m) ? xb[ulong(r0 + 56u + org.y) * x_stride + kk] : half(0.0h);
    \\                }
    \\                op.run(left, right, acc3);
    \\            }
    \\        }
    \\    }
    \\
    \\    nax_store_16x32<decltype(acc0), false>(acc0, yb, y_stride, r0, c0, p.m, p.n, org);
    \\    if (has_r1) nax_store_16x32<decltype(acc1), false>(acc1, yb, y_stride, r0 + 16u, c0, p.m, p.n, org);
    \\    if (has_r2) nax_store_16x32<decltype(acc2), false>(acc2, yb, y_stride, r0 + 32u, c0, p.m, p.n, org);
    \\    if (has_r3) nax_store_16x32<decltype(acc3), false>(acc3, yb, y_stride, r0 + 48u, c0, p.m, p.n, org);
    \\}
    \\
    \\kernel void nax_linear_f16(
    \\    device const half* x [[buffer(0)]], device const half* a [[buffer(1)]], device float* y [[buffer(2)]],
    \\    constant DenseParams& p [[buffer(3)]], uint3 tg_pos [[threadgroup_position_in_grid]],
    \\    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    \\    run_linear_f16_coop<false>(x, a, y, p, tg_pos, sg, lane);
    \\}
    \\kernel void nax_linear_f16_nt(
    \\    device const half* x [[buffer(0)]], device const half* a [[buffer(1)]], device float* y [[buffer(2)]],
    \\    constant DenseParams& p [[buffer(3)]], uint3 tg_pos [[threadgroup_position_in_grid]],
    \\    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    \\    run_linear_f16_coop<true>(x, a, y, p, tg_pos, sg, lane);
    \\}
    \\
    \\// ─────────────────────────────────────────────────────────────────────────────
    \\// 3. Fast Half/NAX Sparse MQA Attention (Alloca=0, Full-Width 16x32x16 Coop NAX)
    \\// ─────────────────────────────────────────────────────────────────────────────
    \\
    \\inline float mqa_pow2_scale(float amax) {
    \\    if (!(amax > 0.0f) || !isfinite(amax)) return 1.0f;
    \\    const int exp = int((as_type<uint>(amax) >> 23) & 0xFFu) - 127;
    \\    const int s_exp = clamp(-exp, -30, 60);
    \\    return as_type<float>(uint(s_exp + 127) << 23);
    \\}
    \\
    \\kernel void nax_mqa_cast_rows_f16(
    \\    device const float* src [[buffer(0)]],
    \\    device half* dst [[buffer(1)]],
    \\    constant MqaParams& p [[buffer(2)]],
    \\    uint row [[threadgroup_position_in_grid]],
    \\    uint tid [[thread_index_in_threadgroup]])
    \\{
    \\    device half* out = dst + ulong(row) * p.dim_pad;
    \\    if (row >= p.n_items) {
    \\        for (uint d = tid; d < p.dim_pad; d += 128u) out[d] = half(0.0h);
    \\        return;
    \\    }
    \\    device const float* in = src + ulong(row) * p.dim;
    \\    for (uint d = tid; d < p.dim_pad; d += 128u) {
    \\        out[d] = (d < p.dim) ? half(in[d]) : half(0.0h);
    \\    }
    \\}
    \\
    \\kernel void nax_mqa_cast_q_f16(
    \\    device const float* q [[buffer(0)]],
    \\    device half* q_h [[buffer(1)]],
    \\    constant MqaParams& p [[buffer(2)]],
    \\    uint grp [[threadgroup_position_in_grid]],
    \\    uint tid [[thread_index_in_threadgroup]])
    \\{
    \\    const uint r = grp / p.heads_pad;
    \\    const uint h = grp - r * p.heads_pad;
    \\    device half* out = q_h + ulong(grp) * p.dim_pad;
    \\    if (h >= p.heads) {
    \\        for (uint d = tid; d < p.dim_pad; d += 128u) out[d] = half(0.0h);
    \\        return;
    \\    }
    \\    device const float* in = q + (ulong(r) * p.heads + h) * p.dim;
    \\    for (uint d = tid; d < p.dim_pad; d += 128u) {
    \\        out[d] = (d < p.dim) ? half(in[d]) : half(0.0h);
    \\    }
    \\}
    \\
    \\// Helper: resolve key pointer (or nullptr if invalid) for query r, key slot idx_k in [0, win + topk)
    \\__attribute__((always_inline)) static inline device const half* mqa_key_ptr(
    \\    device const half* kv_h,
    \\    device const half* ckv_h,
    \\    device const int* sel,
    \\    ulong i_tok,
    \\    ulong batch,
    \\    uint r,
    \\    uint win,
    \\    uint total_k,
    \\    uint idx_k,
    \\    constant MqaParams& p)
    \\{
    \\    if (idx_k < win) return kv_h + (i_tok + 1ul - win + idx_k) * p.dim_pad;
    \\    if (idx_k < total_k) {
    \\        const int cid = sel[ulong(r) * p.topk + (idx_k - win)];
    \\        if (cid >= 0) return ckv_h + (batch * p.n_ckv + ulong(cid)) * p.dim_pad;
    \\    }
    \\    return nullptr;
    \\}
    \\
    \\// 128 threads (4 SGs): 16 heads x 512 dims (each SG owns 16 heads x 128 dims).
    \\// BK = 32 keys per iteration, ZERO K_tg (direct L1/SLC loads via key pointers!), 9.5KB TG, Alloca=0!
    \\struct MqaFwdShared {
    \\    float S_part[4][16 * 32]; // 8192 B
    \\    half P[16 * 32];          // 1024 B
    \\    float m[16];              // 64 B
    \\    float l[16];              // 64 B
    \\    float alpha[16];          // 64 B
    \\};
    \\
    \\kernel void nax_mqa_attn_fwd(
    \\    device const half* q_h [[buffer(0)]],
    \\    device const half* kv_h [[buffer(1)]],
    \\    device const half* ckv_h [[buffer(2)]],
    \\    device const int* sel [[buffer(3)]],
    \\    device const float* sink [[buffer(4)]],
    \\    device float* y [[buffer(5)]],
    \\    device float* lse [[buffer(6)]],
    \\    constant MqaParams& p [[buffer(7)]],
    \\    uint grp [[threadgroup_position_in_grid]],
    \\    uint tid [[thread_index_in_threadgroup]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]])
    \\{
    \\    const uint h_blocks = (p.heads + 15u) >> 4u;
    \\    const uint r = grp / h_blocks;
    \\    const uint h0 = (grp - r * h_blocks) * 16u;
    \\    const ulong i_tok = ulong(p.row_offset) + r;
    \\    const ulong batch = i_tok / p.seq_len;
    \\    const uint pos = uint(i_tok - batch * p.seq_len);
    \\    const uint win = min(pos + 1u, p.window);
    \\    const uint total_k = win + p.topk;
    \\    const uint dp = p.dim_pad;
    \\    const uint d_base = sg * 128u;
    \\    const uint2 org = nax_origin(lane);
    \\
    \\    threadgroup MqaFwdShared tg;
    \\    if (tid < 16u) {
    \\        const uint h = h0 + tid;
    \\        tg.m[tid] = (h < p.heads) ? sink[h] : 0.0f;
    \\        tg.l[tid] = 1.0f;
    \\        tg.alpha[tid] = 1.0f;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\    constexpr auto qk_desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    \\    matmul2d<qk_desc, execution_simdgroup> qk_op;
    \\    constexpr auto pv_desc = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    \\    matmul2d<pv_desc, execution_simdgroup> pv_op;
    \\
    \\    auto q_frag = qk_op.get_left_input_cooperative_tensor<half, half, float>();
    \\    auto k_frag = qk_op.get_right_input_cooperative_tensor<half, half, float>();
    \\    auto s_acc = qk_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(q_frag)>, metal::remove_addrspace_t<decltype(k_frag)>, float>();
    \\    auto p_frag = pv_op.get_left_input_cooperative_tensor<half, half, float>();
    \\    auto v_frag = pv_op.get_right_input_cooperative_tensor<half, half, float>();
    \\    auto of0 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(p_frag)>, metal::remove_addrspace_t<decltype(v_frag)>, float>();
    \\    auto of1 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(p_frag)>, metal::remove_addrspace_t<decltype(v_frag)>, float>();
    \\    auto of2 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(p_frag)>, metal::remove_addrspace_t<decltype(v_frag)>, float>();
    \\    auto of3 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(p_frag)>, metal::remove_addrspace_t<decltype(v_frag)>, float>();
    \\    nax_zero(of0); nax_zero(of1); nax_zero(of2); nax_zero(of3);
    \\
    \\    const device half* qp0 = q_h + (ulong(r) * p.heads_pad + h0 + org.y) * dp + d_base + org.x;
    \\    const device half* qp1 = q_h + (ulong(r) * p.heads_pad + h0 + org.y + 8u) * dp + d_base + org.x;
    \\    const bool d_active = d_base < dp;
    \\
    \\    for (uint j = 0u; j < total_k; j += 32u) {
    \\        // Resolve lane's key pointer for softmax validity (lane 0..31 -> key 0..31)
    \\        const device half* kl_ptr = mqa_key_ptr(kv_h, ckv_h, sel, i_tok, batch, r, win, total_k, j + lane, p);
    \\        const bool lane_valid = (kl_ptr != nullptr);
    \\        if (!simd_any(lane_valid)) continue;
    \\
    \\        // Resolve this lane's 4 key rows for NAX cooperative loads
    \\        const device half* kp0 = mqa_key_ptr(kv_h, ckv_h, sel, i_tok, batch, r, win, total_k, j + org.y, p);
    \\        const device half* kp1 = mqa_key_ptr(kv_h, ckv_h, sel, i_tok, batch, r, win, total_k, j + org.y + 8u, p);
    \\        const device half* kp2 = mqa_key_ptr(kv_h, ckv_h, sel, i_tok, batch, r, win, total_k, j + org.y + 16u, p);
    \\        const device half* kp3 = mqa_key_ptr(kv_h, ckv_h, sel, i_tok, batch, r, win, total_k, j + org.y + 24u, p);
    \\
    \\        // Step 1: QK^T (16x32) over SG's 128-dim slice
    \\        nax_zero(s_acc);
    \\        if (d_active) {
    \\            const uint d_lim = min(128u, dp - d_base);
    \\            for (uint dd = 0u; dd < d_lim; dd += 16u) {
    \\                const half4 q0 = *(const device half4*)(qp0 + dd);
    \\                const half4 q1 = *(const device half4*)(qp1 + dd);
    \\                const uint koff = d_base + dd + org.x;
    \\                const half4 k0 = kp0 ? *(const device half4*)(kp0 + koff) : half4(0.0h);
    \\                const half4 k1 = kp1 ? *(const device half4*)(kp1 + koff) : half4(0.0h);
    \\                const half4 k2 = kp2 ? *(const device half4*)(kp2 + koff) : half4(0.0h);
    \\                const half4 k3 = kp3 ? *(const device half4*)(kp3 + koff) : half4(0.0h);
    \\                NAX_UNROLL for (uint c = 0u; c < 4u; ++c) {
    \\                    q_frag[c] = q0[c]; q_frag[4u + c] = q1[c];
    \\                    k_frag[c] = k0[c]; k_frag[4u + c] = k1[c];
    \\                    k_frag[8u + c] = k2[c]; k_frag[12u + c] = k3[c];
    \\                }
    \\                qk_op.run(q_frag, k_frag, s_acc);
    \\            }
    \\        }
    \\        // Store partial 16x32 scores to tg.S_part[sg] (XOR-swizzled for 1w zero bank conflicts!)
    \\        const uint swz = (org.y & 7u) << 2u;
    \\        const uint c_lo = org.x ^ swz;
    \\        const uint c_hi = (16u + org.x) ^ swz;
    \\        *(threadgroup float4*)(tg.S_part[sg] + org.y * 32u + c_lo) = float4(s_acc[0], s_acc[1], s_acc[2], s_acc[3]);
    \\        *(threadgroup float4*)(tg.S_part[sg] + (org.y + 8u) * 32u + c_lo) = float4(s_acc[4], s_acc[5], s_acc[6], s_acc[7]);
    \\        *(threadgroup float4*)(tg.S_part[sg] + org.y * 32u + c_hi) = float4(s_acc[8], s_acc[9], s_acc[10], s_acc[11]);
    \\        *(threadgroup float4*)(tg.S_part[sg] + (org.y + 8u) * 32u + c_hi) = float4(s_acc[12], s_acc[13], s_acc[14], s_acc[15]);
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        // Step 2: 100% SIMD online softmax (each SG owns 4 heads, each lane 0..31 owns 1 key!)
    \\        NAX_UNROLL for (uint hi = 0u; hi < 4u; ++hi) {
    \\            const uint hr = sg * 4u + hi;
    \\            const uint h = h0 + hr;
    \\            const uint idx_s = hr * 32u + (lane ^ ((hr & 7u) << 2u));
    \\            if (h < p.heads) {
    \\                const float s_sum = (tg.S_part[0][idx_s] + tg.S_part[1][idx_s]) + (tg.S_part[2][idx_s] + tg.S_part[3][idx_s]);
    \\                const float sv = lane_valid ? (s_sum * p.scale) : -INFINITY;
    \\                const float m_old = tg.m[hr];
    \\                const float mx = max(m_old, simd_max(sv));
    \\                const float e = lane_valid ? exp(sv - mx) : 0.0f;
    \\                const float sum_e = simd_sum(e);
    \\                tg.P[idx_s] = half(e);
    \\                if (lane == 0u) {
    \\                    const float sc_a = exp(m_old - mx);
    \\                    tg.alpha[hr] = sc_a;
    \\                    tg.m[hr] = mx;
    \\                    tg.l[hr] = tg.l[hr] * sc_a + sum_e;
    \\                }
    \\            } else {
    \\                tg.P[idx_s] = half(0.0h);
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        // Step 3: Rescale running O and accumulate P[16, 32] @ K[32, 128] via 2x4 NAX 16x32x16 MMAs
    \\        if (d_active) {
    \\            const float a0 = tg.alpha[org.y];
    \\            const float a1 = tg.alpha[org.y + 8u];
    \\            NAX_UNROLL for (uint c = 0u; c < 4u; ++c) {
    \\                of0[c] *= a0; of0[4u + c] *= a1; of0[8u + c] *= a0; of0[12u + c] *= a1;
    \\                of1[c] *= a0; of1[4u + c] *= a1; of1[8u + c] *= a0; of1[12u + c] *= a1;
    \\                of2[c] *= a0; of2[4u + c] *= a1; of2[8u + c] *= a0; of2[12u + c] *= a1;
    \\                of3[c] *= a0; of3[4u + c] *= a1; of3[8u + c] *= a0; of3[12u + c] *= a1;
    \\            }
    \\            // Half 0 (keys 0..15)
    \\            {
    \\                const half4 p0 = *(const threadgroup half4*)(tg.P + org.y * 32u + c_lo);
    \\                const half4 p1 = *(const threadgroup half4*)(tg.P + (org.y + 8u) * 32u + c_lo);
    \\                NAX_UNROLL for (uint c = 0u; c < 4u; ++c) { p_frag[c] = p0[c]; p_frag[4u + c] = p1[c]; }
    \\                #define PV_TILE(OF, D_OFF, KP_A, KP_B) do { \
    \\                    if (d_base + (D_OFF) < dp) { \
    \\                        const uint co = d_base + (D_OFF) + org.x; \
    \\                        const half4 v0 = (KP_A) ? *(const device half4*)((KP_A) + co) : half4(0.0h); \
    \\                        const half4 v1 = (KP_B) ? *(const device half4*)((KP_B) + co) : half4(0.0h); \
    \\                        const half4 v2 = (KP_A) ? *(const device half4*)((KP_A) + co + 16u) : half4(0.0h); \
    \\                        const half4 v3 = (KP_B) ? *(const device half4*)((KP_B) + co + 16u) : half4(0.0h); \
    \\                        NAX_UNROLL for (uint c = 0u; c < 4u; ++c) { \
    \\                            v_frag[c] = v0[c]; v_frag[4u + c] = v1[c]; \
    \\                            v_frag[8u + c] = v2[c]; v_frag[12u + c] = v3[c]; \
    \\                        } \
    \\                        pv_op.run(p_frag, v_frag, OF); \
    \\                    } \
    \\                } while (0)
    \\                PV_TILE(of0, 0u, kp0, kp1);
    \\                PV_TILE(of1, 32u, kp0, kp1);
    \\                PV_TILE(of2, 64u, kp0, kp1);
    \\                PV_TILE(of3, 96u, kp0, kp1);
    \\            }
    \\            // Half 1 (keys 16..31)
    \\            {
    \\                const half4 p0 = *(const threadgroup half4*)(tg.P + org.y * 32u + c_hi);
    \\                const half4 p1 = *(const threadgroup half4*)(tg.P + (org.y + 8u) * 32u + c_hi);
    \\                NAX_UNROLL for (uint c = 0u; c < 4u; ++c) { p_frag[c] = p0[c]; p_frag[4u + c] = p1[c]; }
    \\                PV_TILE(of0, 0u, kp2, kp3);
    \\                PV_TILE(of1, 32u, kp2, kp3);
    \\                PV_TILE(of2, 64u, kp2, kp3);
    \\                PV_TILE(of3, 96u, kp2, kp3);
    \\                #undef PV_TILE
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    if (tid < 16u && (h0 + tid) < p.heads) {
    \\        lse[ulong(r) * p.heads + h0 + tid] = tg.m[tid] + log(tg.l[tid]);
    \\    }
    \\    if (d_active) {
    \\        const uint hy0 = h0 + org.y;
    \\        const uint hy1 = hy0 + 8u;
    \\        const float inv0 = (hy0 < p.heads) ? (1.0f / tg.l[org.y]) : 0.0f;
    \\        const float inv1 = (hy1 < p.heads) ? (1.0f / tg.l[org.y + 8u]) : 0.0f;
    \\        #define STORE_O(OF, D_OFF) do { \
    \\            NAX_UNROLL for (uint ct = 0u; ct < 2u; ++ct) { \
    \\                const uint col = d_base + (D_OFF) + ct * 16u + org.x; \
    \\                if (col < p.dim) { \
    \\                    const uint tail = min(4u, p.dim - col); \
    \\                    if (hy0 < p.heads) { \
    \\                        device float* dst = y + (ulong(r) * p.heads + hy0) * p.dim + col; \
    \\                        for (uint j = 0u; j < tail; ++j) dst[j] = OF[ct * 8u + j] * inv0; \
    \\                    } \
    \\                    if (hy1 < p.heads) { \
    \\                        device float* dst = y + (ulong(r) * p.heads + hy1) * p.dim + col; \
    \\                        for (uint j = 0u; j < tail; ++j) dst[j] = OF[ct * 8u + 4u + j] * inv1; \
    \\                    } \
    \\                } \
    \\            } \
    \\        } while (0)
    \\        STORE_O(of0, 0u);
    \\        STORE_O(of1, 32u);
    \\        STORE_O(of2, 64u);
    \\        STORE_O(of3, 96u);
    \\        #undef STORE_O
    \\    }
    \\}
    \\
    \\// ─────────────────────────────────────────────────────────────────────────────
    \\// MQA Backward Prep & Finish
    \\// ─────────────────────────────────────────────────────────────────────────────
    \\
    \\kernel void nax_mqa_prep_bwd(
    \\    device const float* q [[buffer(0)]],
    \\    device const float* y [[buffer(1)]],
    \\    device const float* dy [[buffer(2)]],
    \\    device const float* lse [[buffer(3)]],
    \\    device const float* sink [[buffer(4)]],
    \\    device half* q_h [[buffer(5)]],
    \\    device half* dy_h [[buffer(6)]],
    \\    device float* centers [[buffer(7)]],
    \\    device float* dy_scale [[buffer(8)]],
    \\    device float* dsink_partial [[buffer(9)]],
    \\    device float* dy_block_max [[buffer(10)]],
    \\    constant MqaParams& p [[buffer(11)]],
    \\    uint grp [[threadgroup_position_in_grid]],
    \\    uint tid [[thread_index_in_threadgroup]])
    \\{
    \\    const uint r = grp / p.heads_pad;
    \\    const uint h = grp - r * p.heads_pad;
    \\    device half* q_out = q_h + ulong(grp) * p.dim_pad;
    \\    device half* dy_out = dy_h + ulong(grp) * p.dim_pad;
    \\    if (h >= p.heads) {
    \\        for (uint d = tid; d < p.dim_pad; d += 128u) {
    \\            q_out[d] = half(0.0h);
    \\            dy_out[d] = half(0.0h);
    \\        }
    \\        return;
    \\    }
    \\    const ulong rh = ulong(r) * p.heads + h;
    \\    device const float* q_in = q + rh * p.dim;
    \\    device const float* y_in = y + rh * p.dim;
    \\    device const float* dy_in = dy + rh * p.dim;
    \\
    \\    float c_sum = 0.0f;
    \\    float amax = 0.0f;
    \\    for (uint d = tid; d < p.dim; d += 128u) {
    \\        const float dv = dy_in[d];
    \\        c_sum += dv * y_in[d];
    \\        amax = max(amax, fabs(dv));
    \\        q_out[d] = half(q_in[d]);
    \\    }
    \\    for (uint d = p.dim + tid; d < p.dim_pad; d += 128u) {
    \\        q_out[d] = half(0.0h);
    \\        dy_out[d] = half(0.0h);
    \\    }
    \\    c_sum = simd_sum(c_sum);
    \\    amax = simd_max(amax);
    \\    threadgroup float tmp_sum[4];
    \\    threadgroup float tmp_max[4];
    \\    if ((tid & 31u) == 0u) {
    \\        tmp_sum[tid >> 5] = c_sum;
    \\        tmp_max[tid >> 5] = amax;
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    const float center = (tmp_sum[0] + tmp_sum[1]) + (tmp_sum[2] + tmp_sum[3]);
    \\    const float row_max = max(max(tmp_max[0], tmp_max[1]), max(tmp_max[2], tmp_max[3]));
    \\    const float sc = mqa_pow2_scale(row_max);
    \\    const bool has_dy = (row_max > 0.0f) && isfinite(row_max);
    \\    if (tid == 0u) {
    \\        centers[rh] = center;
    \\        dy_scale[rh] = has_dy ? sc : 0.0f;
    \\        dy_block_max[rh] = has_dy ? row_max : 0.0f;
    \\        dsink_partial[rh] = -exp(sink[h] - lse[rh]) * center;
    \\    }
    \\    for (uint d = tid; d < p.dim; d += 128u) {
    \\        dy_out[d] = has_dy ? half(dy_in[d] * sc) : half(0.0h);
    \\    }
    \\}
    \\
    \\kernel void nax_mqa_finish_prep(
    \\    device const float* dsink_partial [[buffer(0)]],
    \\    device const float* dy_block_max [[buffer(1)]],
    \\    device float* dsink [[buffer(2)]],
    \\    device float* g_scale [[buffer(3)]],
    \\    constant MqaParams& p [[buffer(4)]],
    \\    uint grp [[threadgroup_position_in_grid]],
    \\    uint tid [[thread_index_in_threadgroup]])
    \\{
    \\    threadgroup float tmp[4];
    \\    if (grp < p.heads) {
    \\        float sum = 0.0f;
    \\        for (uint r = tid; r < p.rows; r += 128u) sum += dsink_partial[ulong(r) * p.heads + grp];
    \\        sum = simd_sum(sum);
    \\        if ((tid & 31u) == 0u) tmp[tid >> 5] = sum;
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        if (tid == 0u) dsink[grp] += (tmp[0] + tmp[1]) + (tmp[2] + tmp[3]);
    \\    } else {
    \\        const ulong total = ulong(p.rows) * p.heads;
    \\        float mx = 0.0f;
    \\        for (ulong i = tid; i < total; i += 128u) mx = max(mx, dy_block_max[i]);
    \\        mx = simd_max(mx);
    \\        if ((tid & 31u) == 0u) tmp[tid >> 5] = mx;
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        if (tid == 0u) {
    \\            const float gmax = max(max(tmp[0], tmp[1]), max(tmp[2], tmp[3]));
    \\            g_scale[0] = (gmax > 0.0f && isfinite(gmax)) ? mqa_pow2_scale(gmax) : 0.0f;
    \\        }
    \\    }
    \\}
    \\
    \\// ─────────────────────────────────────────────────────────────────────────────
    \\// MQA Backward dQ (Alloca=0, Full-Width 16x32x16 Coop NAX, Zero K_tg, 11KB TG)
    \\// ─────────────────────────────────────────────────────────────────────────────
    \\
    \\struct MqaBwdDqShared {
    \\    float S_part[4][16 * 32]; // 8192 B (reused for S then dP)
    \\    float S_red[16 * 32];     // 2048 B
    \\    half dS[16 * 32];         // 1024 B
    \\};
    \\
    \\kernel void nax_mqa_attn_bwd_dq(
    \\    device const half* q_h [[buffer(0)]],
    \\    device const half* dy_h [[buffer(1)]],
    \\    device const half* kv_h [[buffer(2)]],
    \\    device const half* ckv_h [[buffer(3)]],
    \\    device const int* sel [[buffer(4)]],
    \\    device const float* lse [[buffer(5)]],
    \\    device const float* centers [[buffer(6)]],
    \\    device const float* dy_scale [[buffer(7)]],
    \\    device float* dq [[buffer(8)]],
    \\    constant MqaParams& p [[buffer(9)]],
    \\    uint grp [[threadgroup_position_in_grid]],
    \\    uint tid [[thread_index_in_threadgroup]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]])
    \\{
    \\    const uint h_blocks = (p.heads + 15u) >> 4u;
    \\    const uint r = grp / h_blocks;
    \\    const uint h0 = (grp - r * h_blocks) * 16u;
    \\    const ulong i_tok = ulong(p.row_offset) + r;
    \\    const ulong batch = i_tok / p.seq_len;
    \\    const uint pos = uint(i_tok - batch * p.seq_len);
    \\    const uint win = min(pos + 1u, p.window);
    \\    const uint total_k = win + p.topk;
    \\    const uint dp = p.dim_pad;
    \\    const uint d_base = sg * 128u;
    \\    const uint2 org = nax_origin(lane);
    \\
    \\    threadgroup MqaBwdDqShared tg;
    \\    constexpr auto qk_desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    \\    matmul2d<qk_desc, execution_simdgroup> qk_op;
    \\    constexpr auto pv_desc = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    \\    matmul2d<pv_desc, execution_simdgroup> pv_op;
    \\
    \\    auto q_frag = qk_op.get_left_input_cooperative_tensor<half, half, float>();
    \\    auto k_frag = qk_op.get_right_input_cooperative_tensor<half, half, float>();
    \\    auto s_acc = qk_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(q_frag)>, metal::remove_addrspace_t<decltype(k_frag)>, float>();
    \\    auto dp_acc = qk_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(q_frag)>, metal::remove_addrspace_t<decltype(k_frag)>, float>();
    \\    auto ds_frag = pv_op.get_left_input_cooperative_tensor<half, half, float>();
    \\    auto v_frag = pv_op.get_right_input_cooperative_tensor<half, half, float>();
    \\    auto dq0 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ds_frag)>, metal::remove_addrspace_t<decltype(v_frag)>, float>();
    \\    auto dq1 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ds_frag)>, metal::remove_addrspace_t<decltype(v_frag)>, float>();
    \\    auto dq2 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ds_frag)>, metal::remove_addrspace_t<decltype(v_frag)>, float>();
    \\    auto dq3 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(ds_frag)>, metal::remove_addrspace_t<decltype(v_frag)>, float>();
    \\    nax_zero(dq0); nax_zero(dq1); nax_zero(dq2); nax_zero(dq3);
    \\
    \\    const device half* qp0 = q_h + (ulong(r) * p.heads_pad + h0 + org.y) * dp + d_base + org.x;
    \\    const device half* qp1 = q_h + (ulong(r) * p.heads_pad + h0 + org.y + 8u) * dp + d_base + org.x;
    \\    const device half* dyp0 = dy_h + (ulong(r) * p.heads_pad + h0 + org.y) * dp + d_base + org.x;
    \\    const device half* dyp1 = dy_h + (ulong(r) * p.heads_pad + h0 + org.y + 8u) * dp + d_base + org.x;
    \\    const bool d_active = d_base < dp;
    \\    const uint swz = (org.y & 7u) << 2u;
    \\    const uint c_lo = org.x ^ swz;
    \\    const uint c_hi = (16u + org.x) ^ swz;
    \\
    \\    for (uint j = 0u; j < total_k; j += 32u) {
    \\        const bool lane_valid = (mqa_key_ptr(kv_h, ckv_h, sel, i_tok, batch, r, win, total_k, j + lane, p) != nullptr);
    \\        if (!simd_any(lane_valid)) continue;
    \\
    \\        const device half* kp0 = mqa_key_ptr(kv_h, ckv_h, sel, i_tok, batch, r, win, total_k, j + org.y, p);
    \\        const device half* kp1 = mqa_key_ptr(kv_h, ckv_h, sel, i_tok, batch, r, win, total_k, j + org.y + 8u, p);
    \\        const device half* kp2 = mqa_key_ptr(kv_h, ckv_h, sel, i_tok, batch, r, win, total_k, j + org.y + 16u, p);
    \\        const device half* kp3 = mqa_key_ptr(kv_h, ckv_h, sel, i_tok, batch, r, win, total_k, j + org.y + 24u, p);
    \\
    \\        // Fused Phase A+B: Load K ONCE for both S = Q @ K^T and dP_sc = dY_h @ K^T
    \\        nax_zero(s_acc);
    \\        nax_zero(dp_acc);
    \\        if (d_active) {
    \\            const uint d_lim = min(128u, dp - d_base);
    \\            for (uint dd = 0u; dd < d_lim; dd += 16u) {
    \\                const uint koff = d_base + dd + org.x;
    \\                const half4 k0 = kp0 ? *(const device half4*)(kp0 + koff) : half4(0.0h);
    \\                const half4 k1 = kp1 ? *(const device half4*)(kp1 + koff) : half4(0.0h);
    \\                const half4 k2 = kp2 ? *(const device half4*)(kp2 + koff) : half4(0.0h);
    \\                const half4 k3 = kp3 ? *(const device half4*)(kp3 + koff) : half4(0.0h);
    \\                const half4 q0 = *(const device half4*)(qp0 + dd);
    \\                const half4 q1 = *(const device half4*)(qp1 + dd);
    \\                NAX_UNROLL for (uint c = 0u; c < 4u; ++c) {
    \\                    k_frag[c] = k0[c]; k_frag[4u + c] = k1[c];
    \\                    k_frag[8u + c] = k2[c]; k_frag[12u + c] = k3[c];
    \\                    q_frag[c] = q0[c]; q_frag[4u + c] = q1[c];
    \\                }
    \\                qk_op.run(q_frag, k_frag, s_acc);
    \\                const half4 dy0 = *(const device half4*)(dyp0 + dd);
    \\                const half4 dy1 = *(const device half4*)(dyp1 + dd);
    \\                NAX_UNROLL for (uint c = 0u; c < 4u; ++c) {
    \\                    q_frag[c] = dy0[c]; q_frag[4u + c] = dy1[c];
    \\                }
    \\                qk_op.run(q_frag, k_frag, dp_acc);
    \\            }
    \\        }
    \\        *(threadgroup float4*)(tg.S_part[sg] + org.y * 32u + c_lo) = float4(s_acc[0], s_acc[1], s_acc[2], s_acc[3]);
    \\        *(threadgroup float4*)(tg.S_part[sg] + (org.y + 8u) * 32u + c_lo) = float4(s_acc[4], s_acc[5], s_acc[6], s_acc[7]);
    \\        *(threadgroup float4*)(tg.S_part[sg] + org.y * 32u + c_hi) = float4(s_acc[8], s_acc[9], s_acc[10], s_acc[11]);
    \\        *(threadgroup float4*)(tg.S_part[sg] + (org.y + 8u) * 32u + c_hi) = float4(s_acc[12], s_acc[13], s_acc[14], s_acc[15]);
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        NAX_UNROLL for (uint hi = 0u; hi < 4u; ++hi) {
    \\            const uint hr = sg * 4u + hi;
    \\            const uint idx_s = hr * 32u + (lane ^ ((hr & 7u) << 2u));
    \\            tg.S_red[idx_s] = (tg.S_part[0][idx_s] + tg.S_part[1][idx_s]) + (tg.S_part[2][idx_s] + tg.S_part[3][idx_s]);
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        *(threadgroup float4*)(tg.S_part[sg] + org.y * 32u + c_lo) = float4(dp_acc[0], dp_acc[1], dp_acc[2], dp_acc[3]);
    \\        *(threadgroup float4*)(tg.S_part[sg] + (org.y + 8u) * 32u + c_lo) = float4(dp_acc[4], dp_acc[5], dp_acc[6], dp_acc[7]);
    \\        *(threadgroup float4*)(tg.S_part[sg] + org.y * 32u + c_hi) = float4(dp_acc[8], dp_acc[9], dp_acc[10], dp_acc[11]);
    \\        *(threadgroup float4*)(tg.S_part[sg] + (org.y + 8u) * 32u + c_hi) = float4(dp_acc[12], dp_acc[13], dp_acc[14], dp_acc[15]);
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        NAX_UNROLL for (uint hi = 0u; hi < 4u; ++hi) {
    \\            const uint hr = sg * 4u + hi;
    \\            const uint h = h0 + hr;
    \\            const uint idx_s = hr * 32u + (lane ^ ((hr & 7u) << 2u));
    \\            if (h < p.heads && lane_valid) {
    \\                const float dp_sc = (tg.S_part[0][idx_s] + tg.S_part[1][idx_s]) + (tg.S_part[2][idx_s] + tg.S_part[3][idx_s]);
    \\                const ulong rh = ulong(r) * p.heads + h;
    \\                const float prob = exp(tg.S_red[idx_s] * p.scale - lse[rh]);
    \\                const float ds_sc = prob * (dp_sc - centers[rh] * dy_scale[rh]) * p.scale;
    \\                tg.dS[idx_s] = half(ds_sc);
    \\            } else {
    \\                tg.dS[idx_s] = half(0.0h);
    \\            }
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\        // Phase C: dQ_scaled += dS[16, 32] @ K[32, 128]
    \\        if (d_active) {
    \\            #define DQ_TILE(DQ, D_OFF, KP_A, KP_B) do { \
    \\                if (d_base + (D_OFF) < dp) { \
    \\                    const uint co = d_base + (D_OFF) + org.x; \
    \\                    const half4 v0 = (KP_A) ? *(const device half4*)((KP_A) + co) : half4(0.0h); \
    \\                    const half4 v1 = (KP_B) ? *(const device half4*)((KP_B) + co) : half4(0.0h); \
    \\                    const half4 v2 = (KP_A) ? *(const device half4*)((KP_A) + co + 16u) : half4(0.0h); \
    \\                    const half4 v3 = (KP_B) ? *(const device half4*)((KP_B) + co + 16u) : half4(0.0h); \
    \\                    NAX_UNROLL for (uint c = 0u; c < 4u; ++c) { \
    \\                        v_frag[c] = v0[c]; v_frag[4u + c] = v1[c]; \
    \\                        v_frag[8u + c] = v2[c]; v_frag[12u + c] = v3[c]; \
    \\                    } \
    \\                    pv_op.run(ds_frag, v_frag, DQ); \
    \\                } \
    \\            } while (0)
    \\            {
    \\                const half4 p0 = *(const threadgroup half4*)(tg.dS + org.y * 32u + c_lo);
    \\                const half4 p1 = *(const threadgroup half4*)(tg.dS + (org.y + 8u) * 32u + c_lo);
    \\                NAX_UNROLL for (uint c = 0u; c < 4u; ++c) { ds_frag[c] = p0[c]; ds_frag[4u + c] = p1[c]; }
    \\                DQ_TILE(dq0, 0u, kp0, kp1);
    \\                DQ_TILE(dq1, 32u, kp0, kp1);
    \\                DQ_TILE(dq2, 64u, kp0, kp1);
    \\                DQ_TILE(dq3, 96u, kp0, kp1);
    \\            }
    \\            {
    \\                const half4 p0 = *(const threadgroup half4*)(tg.dS + org.y * 32u + c_hi);
    \\                const half4 p1 = *(const threadgroup half4*)(tg.dS + (org.y + 8u) * 32u + c_hi);
    \\                NAX_UNROLL for (uint c = 0u; c < 4u; ++c) { ds_frag[c] = p0[c]; ds_frag[4u + c] = p1[c]; }
    \\                DQ_TILE(dq0, 0u, kp2, kp3);
    \\                DQ_TILE(dq1, 32u, kp2, kp3);
    \\                DQ_TILE(dq2, 64u, kp2, kp3);
    \\                DQ_TILE(dq3, 96u, kp2, kp3);
    \\            }
    \\            #undef DQ_TILE
    \\        }
    \\        threadgroup_barrier(mem_flags::mem_threadgroup);
    \\    }
    \\
    \\    if (d_active) {
    \\        const uint hy0 = h0 + org.y;
    \\        const uint hy1 = hy0 + 8u;
    \\        const float s0 = (hy0 < p.heads) ? dy_scale[ulong(r) * p.heads + hy0] : 0.0f;
    \\        const float s1 = (hy1 < p.heads) ? dy_scale[ulong(r) * p.heads + hy1] : 0.0f;
    \\        const float inv0 = (s0 > 0.0f) ? (1.0f / s0) : 0.0f;
    \\        const float inv1 = (s1 > 0.0f) ? (1.0f / s1) : 0.0f;
    \\        #define STORE_DQ(DQ, D_OFF) do { \
    \\            NAX_UNROLL for (uint ct = 0u; ct < 2u; ++ct) { \
    \\                const uint col = d_base + (D_OFF) + ct * 16u + org.x; \
    \\                if (col < p.dim) { \
    \\                    const uint tail = min(4u, p.dim - col); \
    \\                    if (hy0 < p.heads) { \
    \\                        device float* dst = dq + (ulong(r) * p.heads + hy0) * p.dim + col; \
    \\                        for (uint j = 0u; j < tail; ++j) dst[j] += DQ[ct * 8u + j] * inv0; \
    \\                    } \
    \\                    if (hy1 < p.heads) { \
    \\                        device float* dst = dq + (ulong(r) * p.heads + hy1) * p.dim + col; \
    \\                        for (uint j = 0u; j < tail; ++j) dst[j] += DQ[ct * 8u + 4u + j] * inv1; \
    \\                    } \
    \\                } \
    \\            } \
    \\        } while (0)
    \\        STORE_DQ(dq0, 0u);
    \\        STORE_DQ(dq1, 32u);
    \\        STORE_DQ(dq2, 64u);
    \\        STORE_DQ(dq3, 96u);
    \\        #undef STORE_DQ
    \\    }
    \\}
    \\
    \\// ─────────────────────────────────────────────────────────────────────────────
    \\// MQA Backward Key-Centric Zero-Atomic NAX (Alloca=0, 32 Keys x 32 Heads AT ONCE!)
    \\// 256 threads (8 SGs: sg_k=0..1 owns 16 keys each, sg_d=0..3 owns 128 dims each)
    \\// Cuts Q_h + dY_h DRAM traffic in HALF vs BK=16 while keeping full 16x32x16 NAX!
    \\// ─────────────────────────────────────────────────────────────────────────────
    \\
    \\struct MqaBwdDkShared {
    \\    float S_part[2][4][16 * 32]; // 16384 B (reused for S then dP, XOR-swizzled)
    \\    float S_red[32 * 32];        // 4096 B
    \\    half P_eff[32 * 32];         // 2048 B
    \\    half dS_eff[32 * 32];        // 2048 B
    \\}; // Total: 24,576 B (2 TGs fit in 96 KiB M5U core dynamic TG pool!)
    \\
    \\template<bool SPARSE>
    \\inline void mqa_bwd_dk_block(
    \\    device const half* q_h,
    \\    device const half* dy_h,
    \\    device const half* k_h_buf,
    \\    device const float* lse,
    \\    device const float* centers,
    \\    device const float* dy_scale,
    \\    device const float* g_scale_buf,
    \\    device const uint* block_masks,
    \\    device float* dk_out,
    \\    constant MqaParams& p,
    \\    uint2 tg_pos,
    \\    uint sg,
    \\    uint lane,
    \\    threadgroup MqaBwdDkShared& tg)
    \\{
    \\    const uint blk = tg_pos.x;
    \\    const uint batch = tg_pos.y;
    \\    const uint k_limit = SPARSE ? p.n_ckv : p.seq_len;
    \\    const uint k_local0 = blk * 32u;
    \\    if (k_local0 >= k_limit) return;
    \\    const ulong k_global0 = ulong(batch) * k_limit + k_local0;
    \\    const uint sg_k = sg >> 2u;   // 0..1 (16 keys each -> 32 keys total)
    \\    const uint sg_d = sg & 3u;    // 0..3 (128 dims each -> 512 dims total)
    \\    const uint dp = p.dim_pad;
    \\    const uint d_base = sg_d * 128u;
    \\    const uint my_k_local = k_local0 + sg_k * 16u;
    \\    const bool active_kd = (my_k_local < k_limit) && (d_base < dp);
    \\    const uint2 org = nax_origin(lane);
    \\    const uint swz = (org.y & 7u) << 2u;
    \\    const uint c_lo = org.x ^ swz;
    \\    const uint c_hi = (16u + org.x) ^ swz;
    \\
    \\    const ulong seq_lo = ulong(batch) * p.seq_len;
    \\    const ulong seq_hi = seq_lo + p.seq_len;
    \\    const ulong chunk_lo = ulong(p.row_offset);
    \\    const ulong chunk_hi = chunk_lo + p.rows;
    \\    ulong i_lo = max(seq_lo, chunk_lo);
    \\    ulong i_hi = min(seq_hi, chunk_hi);
    \\    if constexpr (!SPARSE) {
    \\        const ulong win_lo = k_global0;
    \\        const ulong win_hi = k_global0 + 31ul + ulong(p.window);
    \\        i_lo = max(i_lo, win_lo);
    \\        i_hi = min(i_hi, win_hi);
    \\    }
    \\    if (i_lo >= i_hi) return;
    \\
    \\    const float g_sc = g_scale_buf[0];
    \\    if (!(g_sc > 0.0f)) return;
    \\    const float inv_g_sc = 1.0f / g_sc;
    \\
    \\    constexpr auto qk_desc = matmul2d_descriptor(16, 32, 16, false, true, true, matmul2d_descriptor::mode::multiply_accumulate);
    \\    matmul2d<qk_desc, execution_simdgroup> qk_op;
    \\    constexpr auto pv_desc = matmul2d_descriptor(16, 32, 16, false, false, true, matmul2d_descriptor::mode::multiply_accumulate);
    \\    matmul2d<pv_desc, execution_simdgroup> pv_op;
    \\
    \\    auto k_frag = qk_op.get_left_input_cooperative_tensor<half, half, float>();
    \\    auto q_frag = qk_op.get_right_input_cooperative_tensor<half, half, float>();
    \\    auto s_acc = qk_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(k_frag)>, metal::remove_addrspace_t<decltype(q_frag)>, float>();
    \\    auto dp_acc = qk_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(k_frag)>, metal::remove_addrspace_t<decltype(q_frag)>, float>();
    \\    auto w_frag = pv_op.get_left_input_cooperative_tensor<half, half, float>();
    \\    auto v_frag = pv_op.get_right_input_cooperative_tensor<half, half, float>();
    \\    auto dk0 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(w_frag)>, metal::remove_addrspace_t<decltype(v_frag)>, float>();
    \\    auto dk1 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(w_frag)>, metal::remove_addrspace_t<decltype(v_frag)>, float>();
    \\    auto dk2 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(w_frag)>, metal::remove_addrspace_t<decltype(v_frag)>, float>();
    \\    auto dk3 = pv_op.get_destination_cooperative_tensor<metal::remove_addrspace_t<decltype(w_frag)>, metal::remove_addrspace_t<decltype(v_frag)>, float>();
    \\    nax_zero(dk0); nax_zero(dk1); nax_zero(dk2); nax_zero(dk3);
    \\
    \\    const device half* kp0 = k_h_buf + (k_global0 + sg_k * 16u + org.y) * dp + d_base + org.x;
    \\    const device half* kp1 = kp0 + 8ul * dp;
    \\    const ulong dp8 = 8ul * dp;
    \\    const ulong dp16 = 16ul * dp;
    \\    const ulong dp24 = 24ul * dp;
    \\
    \\    for (ulong i_tok = i_lo; i_tok < i_hi; ++i_tok) {
    \\        const uint r = uint(i_tok - chunk_lo);
    \\        uint active_mask = 0xFFFFFFFFu;
    \\        if constexpr (SPARSE) {
    \\            active_mask = block_masks[ulong(r) * p.n_blocks + blk];
    \\            if (active_mask == 0u) continue;
    \\        }
    \\        for (uint h0 = 0u; h0 < p.heads; h0 += 32u) {
    \\            const ulong q_off = (ulong(r) * p.heads_pad + h0 + org.y) * dp + d_base + org.x;
    \\            const device half* qb = q_h + q_off;
    \\            const device half* dyb = dy_h + q_off;
    \\
    \\            // Fused Phase A+B: Load K ONCE for both S = K @ Q^T and dP_sc = K @ dY_h^T
    \\            nax_zero(s_acc);
    \\            nax_zero(dp_acc);
    \\            if (active_kd) {
    \\                const uint d_lim = min(128u, dp - d_base);
    \\                for (uint dd = 0u; dd < d_lim; dd += 16u) {
    \\                    const half4 k0 = *(const device half4*)(kp0 + dd);
    \\                    const half4 k1 = *(const device half4*)(kp1 + dd);
    \\                    const half4 q0 = *(const device half4*)(qb + dd);
    \\                    const half4 q1 = *(const device half4*)(qb + dp8 + dd);
    \\                    const half4 q2 = *(const device half4*)(qb + dp16 + dd);
    \\                    const half4 q3 = *(const device half4*)(qb + dp24 + dd);
    \\                    NAX_UNROLL for (uint c = 0u; c < 4u; ++c) {
    \\                        k_frag[c] = k0[c]; k_frag[4u + c] = k1[c];
    \\                        q_frag[c] = q0[c]; q_frag[4u + c] = q1[c];
    \\                        q_frag[8u + c] = q2[c]; q_frag[12u + c] = q3[c];
    \\                    }
    \\                    qk_op.run(k_frag, q_frag, s_acc);
    \\                    const half4 y0 = *(const device half4*)(dyb + dd);
    \\                    const half4 y1 = *(const device half4*)(dyb + dp8 + dd);
    \\                    const half4 y2 = *(const device half4*)(dyb + dp16 + dd);
    \\                    const half4 y3 = *(const device half4*)(dyb + dp24 + dd);
    \\                    NAX_UNROLL for (uint c = 0u; c < 4u; ++c) {
    \\                        q_frag[c] = y0[c]; q_frag[4u + c] = y1[c];
    \\                        q_frag[8u + c] = y2[c]; q_frag[12u + c] = y3[c];
    \\                    }
    \\                    qk_op.run(k_frag, q_frag, dp_acc);
    \\                }
    \\            }
    \\            *(threadgroup float4*)(tg.S_part[sg_k][sg_d] + org.y * 32u + c_lo) = float4(s_acc[0], s_acc[1], s_acc[2], s_acc[3]);
    \\            *(threadgroup float4*)(tg.S_part[sg_k][sg_d] + (org.y + 8u) * 32u + c_lo) = float4(s_acc[4], s_acc[5], s_acc[6], s_acc[7]);
    \\            *(threadgroup float4*)(tg.S_part[sg_k][sg_d] + org.y * 32u + c_hi) = float4(s_acc[8], s_acc[9], s_acc[10], s_acc[11]);
    \\            *(threadgroup float4*)(tg.S_part[sg_k][sg_d] + (org.y + 8u) * 32u + c_hi) = float4(s_acc[12], s_acc[13], s_acc[14], s_acc[15]);
    \\            threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\            // 8 SGs x 32 lanes = 256 threads reduce 32x32 = 1024 entries (4 per lane)
    \\            NAX_UNROLL for (uint ki = 0u; ki < 4u; ++ki) {
    \\                const uint kr = sg_d * 4u + ki; // 0..15 within sg_k's 16 keys
    \\                const uint ku = sg_k * 16u + kr;
    \\                const uint col_s = lane ^ ((kr & 7u) << 2u);
    \\                const uint src_idx = kr * 32u + col_s;
    \\                tg.S_red[ku * 32u + col_s] = (tg.S_part[sg_k][0][src_idx] + tg.S_part[sg_k][1][src_idx])
    \\                                           + (tg.S_part[sg_k][2][src_idx] + tg.S_part[sg_k][3][src_idx]);
    \\            }
    \\            threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\            *(threadgroup float4*)(tg.S_part[sg_k][sg_d] + org.y * 32u + c_lo) = float4(dp_acc[0], dp_acc[1], dp_acc[2], dp_acc[3]);
    \\            *(threadgroup float4*)(tg.S_part[sg_k][sg_d] + (org.y + 8u) * 32u + c_lo) = float4(dp_acc[4], dp_acc[5], dp_acc[6], dp_acc[7]);
    \\            *(threadgroup float4*)(tg.S_part[sg_k][sg_d] + org.y * 32u + c_hi) = float4(dp_acc[8], dp_acc[9], dp_acc[10], dp_acc[11]);
    \\            *(threadgroup float4*)(tg.S_part[sg_k][sg_d] + (org.y + 8u) * 32u + c_hi) = float4(dp_acc[12], dp_acc[13], dp_acc[14], dp_acc[15]);
    \\            threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\            const uint h = h0 + lane;
    \\            const bool h_valid = h < p.heads;
    \\            const ulong rh = ulong(r) * p.heads + (h_valid ? h : 0u);
    \\            const float lse_v = h_valid ? lse[rh] : 0.0f;
    \\            const float ctr_v = h_valid ? centers[rh] : 0.0f;
    \\            const float dys = h_valid ? dy_scale[rh] : 0.0f;
    \\            const float inv_dys = (dys > 0.0f) ? (1.0f / dys) : 0.0f;
    \\            const float p_mul = g_sc * inv_dys;
    \\            NAX_UNROLL for (uint ki = 0u; ki < 4u; ++ki) {
    \\                const uint kr = sg_d * 4u + ki;
    \\                const uint ku = sg_k * 16u + kr;
    \\                const uint col_s = lane ^ ((kr & 7u) << 2u);
    \\                const uint src_idx = kr * 32u + col_s;
    \\                const uint dst_idx = ku * 32u + col_s;
    \\                bool live = h_valid && (dys > 0.0f) && (k_local0 + ku < k_limit);
    \\                if constexpr (SPARSE) {
    \\                    live = live && (((active_mask >> ku) & 1u) != 0u);
    \\                } else {
    \\                    const ulong t_tok = k_global0 + ku;
    \\                    live = live && (t_tok <= i_tok) && (i_tok < t_tok + ulong(p.window));
    \\                }
    \\                if (live) {
    \\                    const float dp_sc = (tg.S_part[sg_k][0][src_idx] + tg.S_part[sg_k][1][src_idx])
    \\                                      + (tg.S_part[sg_k][2][src_idx] + tg.S_part[sg_k][3][src_idx]);
    \\                    const float prob = exp(tg.S_red[dst_idx] * p.scale - lse_v);
    \\                    const float ds = prob * (dp_sc * inv_dys - ctr_v) * p.scale;
    \\                    tg.dS_eff[dst_idx] = half(ds * g_sc);
    \\                    tg.P_eff[dst_idx] = half(prob * p_mul);
    \\                } else {
    \\                    tg.dS_eff[dst_idx] = half(0.0h);
    \\                    tg.P_eff[dst_idx] = half(0.0h);
    \\                }
    \\            }
    \\            threadgroup_barrier(mem_flags::mem_threadgroup);
    \\
    \\            // Phase C: dK += dS_eff[16, 32] @ Q[32, 128] + P_eff[16, 32] @ dY[32, 128]
    \\            if (active_kd) {
    \\                const uint k_row_base = sg_k * 16u;
    \\                #define DK_ACC(DK, D_OFF, P_BASE) do { \
    \\                    if (d_base + (D_OFF) < dp) { \
    \\                        const half4 v0 = *(const device half4*)((P_BASE) + (D_OFF)); \
    \\                        const half4 v1 = *(const device half4*)((P_BASE) + dp8 + (D_OFF)); \
    \\                        const half4 v2 = *(const device half4*)((P_BASE) + (D_OFF) + 16u); \
    \\                        const half4 v3 = *(const device half4*)((P_BASE) + dp8 + (D_OFF) + 16u); \
    \\                        NAX_UNROLL for (uint c = 0u; c < 4u; ++c) { \
    \\                            v_frag[c] = v0[c]; v_frag[4u + c] = v1[c]; \
    \\                            v_frag[8u + c] = v2[c]; v_frag[12u + c] = v3[c]; \
    \\                        } \
    \\                        pv_op.run(w_frag, v_frag, DK); \
    \\                    } \
    \\                } while (0)
    \\                // Heads 0..15: dS @ Q then P @ dY
    \\                {
    \\                    const half4 ds0 = *(const threadgroup half4*)(tg.dS_eff + (k_row_base + org.y) * 32u + c_lo);
    \\                    const half4 ds1 = *(const threadgroup half4*)(tg.dS_eff + (k_row_base + org.y + 8u) * 32u + c_lo);
    \\                    NAX_UNROLL for (uint c = 0u; c < 4u; ++c) { w_frag[c] = ds0[c]; w_frag[4u + c] = ds1[c]; }
    \\                    DK_ACC(dk0, 0u, qb);
    \\                    DK_ACC(dk1, 32u, qb);
    \\                    DK_ACC(dk2, 64u, qb);
    \\                    DK_ACC(dk3, 96u, qb);
    \\                    const half4 pr0 = *(const threadgroup half4*)(tg.P_eff + (k_row_base + org.y) * 32u + c_lo);
    \\                    const half4 pr1 = *(const threadgroup half4*)(tg.P_eff + (k_row_base + org.y + 8u) * 32u + c_lo);
    \\                    NAX_UNROLL for (uint c = 0u; c < 4u; ++c) { w_frag[c] = pr0[c]; w_frag[4u + c] = pr1[c]; }
    \\                    DK_ACC(dk0, 0u, dyb);
    \\                    DK_ACC(dk1, 32u, dyb);
    \\                    DK_ACC(dk2, 64u, dyb);
    \\                    DK_ACC(dk3, 96u, dyb);
    \\                }
    \\                // Heads 16..31: dS @ Q then P @ dY
    \\                if (h0 + 16u < p.heads) {
    \\                    const half4 ds0 = *(const threadgroup half4*)(tg.dS_eff + (k_row_base + org.y) * 32u + c_hi);
    \\                    const half4 ds1 = *(const threadgroup half4*)(tg.dS_eff + (k_row_base + org.y + 8u) * 32u + c_hi);
    \\                    NAX_UNROLL for (uint c = 0u; c < 4u; ++c) { w_frag[c] = ds0[c]; w_frag[4u + c] = ds1[c]; }
    \\                    DK_ACC(dk0, 0u, qb + dp16);
    \\                    DK_ACC(dk1, 32u, qb + dp16);
    \\                    DK_ACC(dk2, 64u, qb + dp16);
    \\                    DK_ACC(dk3, 96u, qb + dp16);
    \\                    const half4 pr0 = *(const threadgroup half4*)(tg.P_eff + (k_row_base + org.y) * 32u + c_hi);
    \\                    const half4 pr1 = *(const threadgroup half4*)(tg.P_eff + (k_row_base + org.y + 8u) * 32u + c_hi);
    \\                    NAX_UNROLL for (uint c = 0u; c < 4u; ++c) { w_frag[c] = pr0[c]; w_frag[4u + c] = pr1[c]; }
    \\                    DK_ACC(dk0, 0u, dyb + dp16);
    \\                    DK_ACC(dk1, 32u, dyb + dp16);
    \\                    DK_ACC(dk2, 64u, dyb + dp16);
    \\                    DK_ACC(dk3, 96u, dyb + dp16);
    \\                }
    \\                #undef DK_ACC
    \\            }
    \\            threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        }
    \\    }
    \\
    \\    if (active_kd) {
    \\        const uint ky0 = my_k_local + org.y;
    \\        const uint ky1 = ky0 + 8u;
    \\        #define STORE_DK(DK, D_OFF) do { \
    \\            NAX_UNROLL for (uint ct = 0u; ct < 2u; ++ct) { \
    \\                const uint col = d_base + (D_OFF) + ct * 16u + org.x; \
    \\                if (col < p.dim) { \
    \\                    const uint tail = min(4u, p.dim - col); \
    \\                    if (ky0 < k_limit) { \
    \\                        device float* dst = dk_out + (k_global0 + sg_k * 16u + org.y) * p.dim + col; \
    \\                        for (uint j = 0u; j < tail; ++j) dst[j] += DK[ct * 8u + j] * inv_g_sc; \
    \\                    } \
    \\                    if (ky1 < k_limit) { \
    \\                        device float* dst = dk_out + (k_global0 + sg_k * 16u + org.y + 8u) * p.dim + col; \
    \\                        for (uint j = 0u; j < tail; ++j) dst[j] += DK[ct * 8u + 4u + j] * inv_g_sc; \
    \\                    } \
    \\                } \
    \\            } \
    \\        } while (0)
    \\        STORE_DK(dk0, 0u);
    \\        STORE_DK(dk1, 32u);
    \\        STORE_DK(dk2, 64u);
    \\        STORE_DK(dk3, 96u);
    \\        #undef STORE_DK
    \\    }
    \\}
    \\
    \\kernel void nax_mqa_attn_bwd_dk_win(
    \\    device const half* q_h [[buffer(0)]],
    \\    device const half* dy_h [[buffer(1)]],
    \\    device const half* kv_h [[buffer(2)]],
    \\    device const float* lse [[buffer(3)]],
    \\    device const float* centers [[buffer(4)]],
    \\    device const float* dy_scale [[buffer(5)]],
    \\    device const float* g_scale [[buffer(6)]],
    \\    device float* dkv [[buffer(7)]],
    \\    constant MqaParams& p [[buffer(8)]],
    \\    uint2 tg_pos [[threadgroup_position_in_grid]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]])
    \\{
    \\    threadgroup MqaBwdDkShared tg;
    \\    mqa_bwd_dk_block<false>(q_h, dy_h, kv_h, lse, centers, dy_scale, g_scale, nullptr, dkv, p, tg_pos, sg, lane, tg);
    \\}
    \\
    \\kernel void nax_mqa_ckv_zero_masks(
    \\    device uint* block_masks [[buffer(0)]],
    \\    device uint* dup_count [[buffer(1)]],
    \\    constant MqaParams& p [[buffer(2)]],
    \\    uint grp [[threadgroup_position_in_grid]],
    \\    uint tid [[thread_index_in_threadgroup]])
    \\{
    \\    const uint idx = grp * 128u + tid;
    \\    if (idx == 0u) dup_count[0] = 0u;
    \\    if (idx < p.n_items) block_masks[idx] = 0u;
    \\}
    \\
    \\kernel void nax_mqa_ckv_build_masks(
    \\    device const int* sel [[buffer(0)]],
    \\    device atomic_uint* block_masks [[buffer(1)]],
    \\    device uint2* dup_list [[buffer(2)]],
    \\    device atomic_uint* dup_count [[buffer(3)]],
    \\    constant MqaParams& p [[buffer(4)]],
    \\    uint r [[threadgroup_position_in_grid]],
    \\    uint tid [[thread_index_in_threadgroup]])
    \\{
    \\    device const int* row_sel = sel + ulong(r) * p.topk;
    \\    device atomic_uint* row_masks = block_masks + ulong(r) * p.n_blocks;
    \\    for (uint j = tid; j < p.topk; j += 128u) {
    \\        const int id = row_sel[j];
    \\        if (id < 0) continue;
    \\        const uint uid = uint(id);
    \\        if (uid >= p.n_ckv) continue;
    \\        const uint blk = uid >> 5u;
    \\        const uint bit = 1u << (uid & 31u);
    \\        const uint old = atomic_fetch_or_explicit(row_masks + blk, bit, memory_order_relaxed);
    \\        if ((old & bit) != 0u) {
    \\            const uint slot = atomic_fetch_add_explicit(dup_count, 1u, memory_order_relaxed);
    \\            if (slot < p.max_dups) dup_list[slot] = uint2(r, uid);
    \\        }
    \\    }
    \\}
    \\
    \\kernel void nax_mqa_attn_bwd_dckv(
    \\    device const half* q_h [[buffer(0)]],
    \\    device const half* dy_h [[buffer(1)]],
    \\    device const half* ckv_h [[buffer(2)]],
    \\    device const float* lse [[buffer(3)]],
    \\    device const float* centers [[buffer(4)]],
    \\    device const float* dy_scale [[buffer(5)]],
    \\    device const float* g_scale [[buffer(6)]],
    \\    device const uint* block_masks [[buffer(7)]],
    \\    device float* dckv [[buffer(8)]],
    \\    constant MqaParams& p [[buffer(9)]],
    \\    uint2 tg_pos [[threadgroup_position_in_grid]],
    \\    uint sg [[simdgroup_index_in_threadgroup]],
    \\    uint lane [[thread_index_in_simdgroup]])
    \\{
    \\    threadgroup MqaBwdDkShared tg;
    \\    mqa_bwd_dk_block<true>(q_h, dy_h, ckv_h, lse, centers, dy_scale, g_scale, block_masks, dckv, p, tg_pos, sg, lane, tg);
    \\}
    \\
    \\kernel void nax_mqa_attn_bwd_dckv_dups(
    \\    device const float* q [[buffer(0)]],
    \\    device const float* dy [[buffer(1)]],
    \\    device const float* ckv [[buffer(2)]],
    \\    device const float* lse [[buffer(3)]],
    \\    device const float* centers [[buffer(4)]],
    \\    device const uint2* dup_list [[buffer(5)]],
    \\    device const uint* dup_count [[buffer(6)]],
    \\    device float* dckv [[buffer(7)]],
    \\    constant MqaParams& p [[buffer(8)]],
    \\    uint tid [[thread_index_in_threadgroup]])
    \\{
    \\    const uint n_dups = min(dup_count[0], p.max_dups);
    \\    if (n_dups == 0u) return;
    \\    threadgroup float tmp_s[4];
    \\    threadgroup float tmp_dp[4];
    \\    for (uint idx = 0u; idx < n_dups; ++idx) {
    \\        const uint2 entry = dup_list[idx];
    \\        const uint r = entry.x;
    \\        const uint cid = entry.y;
    \\        const ulong i_tok = ulong(p.row_offset) + r;
    \\        const ulong batch = i_tok / p.seq_len;
    \\        const ulong k_off = (batch * p.n_ckv + cid) * p.dim;
    \\        for (uint h = 0u; h < p.heads; ++h) {
    \\            const ulong rh = ulong(r) * p.heads + h;
    \\            const ulong q_off = rh * p.dim;
    \\            float s = 0.0f, dp = 0.0f;
    \\            for (uint d = tid; d < p.dim; d += 128u) {
    \\                const float kv = ckv[k_off + d];
    \\                s += q[q_off + d] * kv;
    \\                dp += dy[q_off + d] * kv;
    \\            }
    \\            s = simd_sum(s);
    \\            dp = simd_sum(dp);
    \\            if ((tid & 31u) == 0u) { tmp_s[tid >> 5] = s; tmp_dp[tid >> 5] = dp; }
    \\            threadgroup_barrier(mem_flags::mem_threadgroup);
    \\            const float s_tot = (tmp_s[0] + tmp_s[1]) + (tmp_s[2] + tmp_s[3]);
    \\            const float dp_tot = (tmp_dp[0] + tmp_dp[1]) + (tmp_dp[2] + tmp_dp[3]);
    \\            const float prob = exp(s_tot * p.scale - lse[rh]);
    \\            const float ds = prob * (dp_tot - centers[rh]) * p.scale;
    \\            for (uint d = tid; d < p.dim; d += 128u) {
    \\                dckv[k_off + d] += ds * q[q_off + d] + prob * dy[q_off + d];
    \\            }
    \\            threadgroup_barrier(mem_flags::mem_threadgroup);
    \\        }
    \\    }
    \\}
    \\
;

// ─────────────────────────────────────────────────────────────────────────────
// GPU-vs-CPU Parity Tests & M5 Ultra Micro-Benchmarks
// ─────────────────────────────────────────────────────────────────────────────

const testing = std.testing;

fn fillRandF32(dst: []f32, seed: u64, scale: f32) void {
    var s = seed +% 0x9E3779B97F4A7C15;
    for (dst) |*v| {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        const r = s *% 0x2545F4914F6CDD1D;
        const u: f32 = @as(f32, @floatFromInt(@as(u32, @truncate(r >> 40)))) / @as(f32, 1 << 24);
        v.* = (u * 2.0 - 1.0) * scale;
    }
}

fn fillRandF16(dst: []f16, seed: u64, scale: f32) void {
    var s = seed +% 0x9E3779B97F4A7C15;
    for (dst) |*v| {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        const r = s *% 0x2545F4914F6CDD1D;
        const u: f32 = @as(f32, @floatFromInt(@as(u32, @truncate(r >> 40)))) / @as(f32, 1 << 24);
        v.* = @floatCast((u * 2.0 - 1.0) * scale);
    }
}

fn fillCodes(words: []u16, seed: usize) void {
    for (words, 0..) |*v, i| v.* = @truncate(i * 7919 + seed * 313 + 157);
}

fn expectClose(ref: []const f32, got: []const f32, atol: f32, rtol: f32) !void {
    try testing.expectEqual(ref.len, got.len);
    var max_err: f32 = 0;
    var worst_ref: f32 = 0;
    var worst_got: f32 = 0;
    var worst_i: usize = 0;
    for (ref, got, 0..) |r, g, i| {
        try testing.expect(std.math.isFinite(g));
        const err = @abs(r - g);
        const tol = atol + rtol * @abs(r);
        if (err > tol) {
            if (err > max_err) {
                max_err = err;
                worst_ref = r;
                worst_got = g;
                worst_i = i;
            }
        }
    }
    if (max_err > 0) {
        std.debug.print("\n[expectClose FAIL] idx={d} ref={d:.6} got={d:.6} abs_err={d:.6} (atol={d} rtol={d})\n", .{
            worst_i, worst_ref, worst_got, max_err, atol, rtol,
        });
        return error.TestExpectedApproxEqAbs;
    }
}

fn requireNax(ctx: *metal_ctx.Ctx) !void {
    if (!available(ctx)) return error.SkipZigTest;
}

test "tune_nax_gpu: stq_linear parity (pair1/spec1, pack/pair_major, nt=false/true, G=1/3)" {
    try metal_ctx.requireGpu();
    const ctx = try metal_ctx.default();
    try requireNax(ctx);
    try ensureCompiled(ctx);

    var cpu = try tune_ops.Ops.init(testing.allocator, null);
    defer cpu.deinit();

    const alloc = testing.allocator;
    const cases = [_]struct {
        cb: tune_ops.Codebook,
        order: fmt.TileOrder,
        n_hw: usize,
        m: usize,
        g: usize,
        it: usize,
        ot: usize,
    }{
        .{ .cb = .pair1, .order = .pack, .n_hw = 44, .m = 13, .g = 1, .it = 4, .ot = 6 },
        .{ .cb = .pair1, .order = .pair_major, .n_hw = 44, .m = 71, .g = 2, .it = 8, .ot = 6 },
        .{ .cb = .pair1, .order = .pack, .n_hw = 64, .m = 64, .g = 1, .it = 8, .ot = 8 },
        .{ .cb = .spec1, .order = .pack, .n_hw = 48, .m = 19, .g = 1, .it = 4, .ot = 6 },
        .{ .cb = .spec1, .order = .pair_major, .n_hw = 32, .m = 67, .g = 3, .it = 6, .ot = 4 },
    };

    for (cases, 0..) |tc, ci| {
        const bank = tune_ops.Bank{
            .experts = tc.g,
            .it = tc.it,
            .ot = tc.ot,
            .n = tc.n_hw,
            .order = tc.order,
        };
        const in_dim = tc.it * 16;
        const out_dim = tc.ot * 16;
        const words = try alloc.alloc(u16, tc.g * tc.it * tc.ot * tc.n_hw);
        defer alloc.free(words);
        fillCodes(words, ci + 1);
        const codes = tune_ops.Codes{ .words = words, .bank = bank, .codebook = tc.cb };
        const spec = try stqDecodeSpec(codes);

        const a_f16 = try alloc.alloc(f16, tc.g * in_dim * out_dim);
        defer alloc.free(a_f16);
        if (tc.cb == .pair1) try cpu.decodePair1Inner(words, a_f16, bank) else try cpu.decodeSpec1Inner(words, a_f16, bank);

        for ([_]bool{ false, true }) |nt| {
            const k = if (nt) out_dim else in_dim;
            const n = if (nt) in_dim else out_dim;
            const x = try alloc.alloc(f16, tc.m * tc.g * k);
            defer alloc.free(x);
            fillRandF16(x, ci * 13 + @intFromBool(nt) + 1, 0.5);

            const ref = try alloc.alloc(f32, tc.m * tc.g * n);
            defer alloc.free(ref);
            for (0..tc.m) |r| {
                for (0..tc.g) |g| {
                    const xr = x[(r * tc.g + g) * k ..][0..k];
                    const ab = a_f16[g * in_dim * out_dim ..];
                    for (0..n) |c| {
                        var acc: f32 = 0;
                        for (0..k) |j| {
                            const w = if (nt) ab[c * out_dim + j] else ab[j * out_dim + c];
                            acc += @as(f32, xr[j]) * @as(f32, w);
                        }
                        ref[(r * tc.g + g) * n + c] = acc;
                    }
                }
            }

            const e_x = try ctx.acquirePooled(x.len * @sizeOf(f16));
            defer ctx.releasePooled(e_x);
            const e_c = try ctx.acquirePooled(words.len * @sizeOf(u16));
            defer ctx.releasePooled(e_c);
            const e_y = try ctx.acquirePooled(ref.len * @sizeOf(f32));
            defer ctx.releasePooled(e_y);
            @memcpy(e_x.buf.bytes()[0 .. x.len * @sizeOf(f16)], std.mem.sliceAsBytes(x));
            @memcpy(e_c.buf.bytes()[0 .. words.len * @sizeOf(u16)], std.mem.sliceAsBytes(words));

            const pass = ctx.begin();
            try encodeStqLinear(ctx, pass, .{ .buffer = e_x.buf, .offset = 0 }, .{ .buffer = e_c.buf, .offset = 0 }, .{ .buffer = e_y.buf, .offset = 0 }, spec, tc.m, tc.g, nt);
            try pass.commit().wait();

            const got = try alloc.alloc(f32, ref.len);
            defer alloc.free(got);
            @memcpy(std.mem.sliceAsBytes(got), e_y.buf.bytes()[0 .. ref.len * @sizeOf(f32)]);
            try expectClose(ref, got, 1e-3, 1e-3);
        }
    }
}

test "tune_nax_gpu: stq_ragged parity (empty experts, variable rows, expert_ids remap, bm=32/64)" {
    try metal_ctx.requireGpu();
    const ctx = try metal_ctx.default();
    try requireNax(ctx);
    try ensureCompiled(ctx);

    var cpu = try tune_ops.Ops.init(testing.allocator, null);
    defer cpu.deinit();

    const alloc = testing.allocator;
    const total_e: usize = 10;
    const it: usize = 8;
    const ot: usize = 6;
    const in_dim = it * 16;
    const out_dim = ot * 16;

    const expert_ids = [_]u32{ 1, 3, 5, 6, 8 };
    const counts_cases = [_][5]u32{
        .{ 3, 17, 1, 32, 19 },
        .{ 0, 65, 13, 128, 7 },
    };

    for ([_]tune_ops.Codebook{ .pair1, .spec1 }) |cb| {
        for ([_]fmt.TileOrder{ .pack, .pair_major }) |order| {
            const n_hw: usize = if (cb == .pair1) 44 else 48;
            const bank = tune_ops.Bank{
                .experts = total_e,
                .it = it,
                .ot = ot,
                .n = n_hw,
                .order = order,
            };
            const words = try alloc.alloc(u16, total_e * it * ot * n_hw);
            defer alloc.free(words);
            fillCodes(words, @as(usize, @backingInt(cb)) * 7 + @as(usize, @backingInt(order)) + 3);
            const codes = tune_ops.Codes{ .words = words, .bank = bank, .codebook = cb };
            const spec = try stqDecodeSpec(codes);

            const a_all = try alloc.alloc(f16, total_e * in_dim * out_dim);
            defer alloc.free(a_all);
            if (cb == .pair1) try cpu.decodePair1Inner(words, a_all, bank) else try cpu.decodeSpec1Inner(words, a_all, bank);

            for (counts_cases, 0..) |cnts, ci| {
                var seg_starts: [expert_ids.len + 1]u32 = undefined;
                seg_starts[0] = 0;
                for (cnts, 0..) |c, i| seg_starts[i + 1] = seg_starts[i] + c;
                const total_rows: usize = seg_starts[expert_ids.len];

                const a_active = try alloc.alloc(f16, expert_ids.len * in_dim * out_dim);
                defer alloc.free(a_active);
                for (expert_ids, 0..) |eid, slot| {
                    @memcpy(
                        a_active[slot * in_dim * out_dim ..][0 .. in_dim * out_dim],
                        a_all[eid * in_dim * out_dim ..][0 .. in_dim * out_dim],
                    );
                }

                for ([_]bool{ false, true }) |nt| {
                    const k = if (nt) out_dim else in_dim;
                    const n = if (nt) in_dim else out_dim;
                    const x = try alloc.alloc(f16, total_rows * k);
                    defer alloc.free(x);
                    fillRandF16(x, ci * 31 + @intFromBool(nt) + 5, 0.5);

                    const ref = try alloc.alloc(f32, total_rows * n);
                    defer alloc.free(ref);
                    try cpu.groupedGemmF16(x, a_active, &seg_starts, ref, k, n, nt);

                    for ([_]u32{ 32, 64 }) |bm| {
                        const tmap = try buildRaggedTileMap(alloc, &seg_starts, bm);
                        defer alloc.free(tmap);

                        const e_x = try ctx.acquirePooled(x.len * @sizeOf(f16));
                        defer ctx.releasePooled(e_x);
                        const e_c = try ctx.acquirePooled(words.len * @sizeOf(u16));
                        defer ctx.releasePooled(e_c);
                        const e_eid = try ctx.acquirePooled(expert_ids.len * @sizeOf(u32));
                        defer ctx.releasePooled(e_eid);
                        const e_ss = try ctx.acquirePooled(seg_starts.len * @sizeOf(u32));
                        defer ctx.releasePooled(e_ss);
                        const e_tm = try ctx.acquirePooled(@max(tmap.len * @sizeOf(TileMapEntry), 16));
                        defer ctx.releasePooled(e_tm);
                        const e_y = try ctx.acquirePooled(ref.len * @sizeOf(f32));
                        defer ctx.releasePooled(e_y);

                        @memcpy(e_x.buf.bytes()[0 .. x.len * @sizeOf(f16)], std.mem.sliceAsBytes(x));
                        @memcpy(e_c.buf.bytes()[0 .. words.len * @sizeOf(u16)], std.mem.sliceAsBytes(words));
                        @memcpy(e_eid.buf.bytes()[0 .. expert_ids.len * @sizeOf(u32)], std.mem.sliceAsBytes(&expert_ids));
                        @memcpy(e_ss.buf.bytes()[0 .. seg_starts.len * @sizeOf(u32)], std.mem.sliceAsBytes(&seg_starts));
                        @memcpy(e_tm.buf.bytes()[0 .. tmap.len * @sizeOf(TileMapEntry)], std.mem.sliceAsBytes(tmap));

                        const pass = ctx.begin();
                        try encodeStqRagged(
                            ctx,
                            pass,
                            .{ .buffer = e_x.buf, .offset = 0 },
                            .{ .buffer = e_c.buf, .offset = 0 },
                            .{ .buffer = e_eid.buf, .offset = 0 },
                            .{ .buffer = e_ss.buf, .offset = 0 },
                            .{ .buffer = e_tm.buf, .offset = 0 },
                            .{ .buffer = e_y.buf, .offset = 0 },
                            spec,
                            tmap.len,
                            bm,
                            nt,
                        );
                        try pass.commit().wait();

                        const got = try alloc.alloc(f32, ref.len);
                        defer alloc.free(got);
                        @memcpy(std.mem.sliceAsBytes(got), e_y.buf.bytes()[0 .. ref.len * @sizeOf(f32)]);
                        try expectClose(ref, got, 1e-3, 1e-3);
                    }
                }
            }
        }
    }
}

test "tune_nax_gpu: dense_bf16_nt and linear_f16 parity (edge & interior shapes)" {
    try metal_ctx.requireGpu();
    const ctx = try metal_ctx.default();
    try requireNax(ctx);
    try ensureCompiled(ctx);

    var cpu = try tune_ops.Ops.init(testing.allocator, null);
    defer cpu.deinit();
    const alloc = testing.allocator;

    const bf_cases = [_][3]usize{
        .{ 1, 17, 3 },
        .{ 19, 65, 37 },
        .{ 64, 128, 128 },
        .{ 73, 193, 96 },
    };
    for (bf_cases, 0..) |sh, ci| {
        const m = sh[0];
        const n = sh[1];
        const k = sh[2];
        const x = try alloc.alloc(f32, m * k);
        defer alloc.free(x);
        const w_f32 = try alloc.alloc(f32, n * k);
        defer alloc.free(w_f32);
        const w_bf16 = try alloc.alloc(u16, n * k);
        defer alloc.free(w_bf16);
        fillRandF32(x, ci * 19 + 1, 0.5);
        fillRandF32(w_f32, ci * 19 + 2, 0.5);
        const x_bf_ref = try alloc.alloc(f32, m * k);
        defer alloc.free(x_bf_ref);
        for (x, x_bf_ref) |v, *dst| {
            const bits: u32 = @bitCast(v);
            const rounded: u32 = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000;
            dst.* = @bitCast(rounded);
        }
        for (w_f32, w_bf16) |v, *dst| dst.* = @truncate(@as(u32, @bitCast(v)) >> 16);

        const ref = try alloc.alloc(f32, m * n);
        defer alloc.free(ref);
        const got = try alloc.alloc(f32, m * n);
        defer alloc.free(got);

        for ([_]bool{ false, true }) |add| {
            @memset(ref, 0.25);
            @memset(got, 0.25);
            try cpu.gemmBf16ToF32(x_bf_ref, w_bf16, ref, m, n, k, true);
            if (add) {
                for (ref) |*v| v.* += 0.25;
            }
            const e_x = try ctx.acquirePooled(x.len * @sizeOf(f32));
            defer ctx.releasePooled(e_x);
            const e_w = try ctx.acquirePooled(w_bf16.len * @sizeOf(u16));
            defer ctx.releasePooled(e_w);
            const e_y = try ctx.acquirePooled(got.len * @sizeOf(f32));
            defer ctx.releasePooled(e_y);
            @memcpy(e_x.buf.bytes()[0 .. x.len * @sizeOf(f32)], std.mem.sliceAsBytes(x));
            @memcpy(e_w.buf.bytes()[0 .. w_bf16.len * @sizeOf(u16)], std.mem.sliceAsBytes(w_bf16));
            @memcpy(e_y.buf.bytes()[0 .. got.len * @sizeOf(f32)], std.mem.sliceAsBytes(got));

            const pass = ctx.begin();
            try encodeDenseBf16Nt(ctx, pass, .{ .buffer = e_x.buf, .offset = 0 }, .{ .buffer = e_w.buf, .offset = 0 }, .{ .buffer = e_y.buf, .offset = 0 }, m, n, k, add);
            try pass.commit().wait();

            @memcpy(std.mem.sliceAsBytes(got), e_y.buf.bytes()[0 .. got.len * @sizeOf(f32)]);
            try expectClose(ref, got, 1e-3, 1e-3);
        }
    }

    const f16_cases = [_][4]usize{
        .{ 13, 1, 64, 65 },
        .{ 64, 1, 128, 128 },
        .{ 71, 1, 96, 131 },
        .{ 19, 3, 64, 64 },
    };
    for (f16_cases, 0..) |sh, ci| {
        const m = sh[0];
        const g = sh[1];
        const k = sh[2];
        const n = sh[3];
        for ([_]bool{ false, true }) |nt| {
            const x = try alloc.alloc(f16, m * g * k);
            defer alloc.free(x);
            const a = try alloc.alloc(f16, g * k * n);
            defer alloc.free(a);
            fillRandF16(x, ci * 23 + @intFromBool(nt) + 1, 0.5);
            fillRandF16(a, ci * 23 + @intFromBool(nt) + 2, 0.5);

            const ref = try alloc.alloc(f32, m * g * n);
            defer alloc.free(ref);
            for (0..m) |r| {
                for (0..g) |grp| {
                    const xr = x[(r * g + grp) * k ..][0..k];
                    const ab = a[grp * k * n ..];
                    for (0..n) |c| {
                        var acc: f32 = 0;
                        for (0..k) |j| {
                            const w = if (nt) ab[c * k + j] else ab[j * n + c];
                            acc += @as(f32, xr[j]) * @as(f32, w);
                        }
                        ref[(r * g + grp) * n + c] = acc;
                    }
                }
            }

            const e_x = try ctx.acquirePooled(x.len * @sizeOf(f16));
            defer ctx.releasePooled(e_x);
            const e_a = try ctx.acquirePooled(a.len * @sizeOf(f16));
            defer ctx.releasePooled(e_a);
            const e_y = try ctx.acquirePooled(ref.len * @sizeOf(f32));
            defer ctx.releasePooled(e_y);
            @memcpy(e_x.buf.bytes()[0 .. x.len * @sizeOf(f16)], std.mem.sliceAsBytes(x));
            @memcpy(e_a.buf.bytes()[0 .. a.len * @sizeOf(f16)], std.mem.sliceAsBytes(a));

            const pass = ctx.begin();
            try encodeLinearF16(ctx, pass, .{ .buffer = e_x.buf, .offset = 0 }, .{ .buffer = e_a.buf, .offset = 0 }, .{ .buffer = e_y.buf, .offset = 0 }, m, g, k, n, nt);
            try pass.commit().wait();

            const got = try alloc.alloc(f32, ref.len);
            defer alloc.free(got);
            @memcpy(std.mem.sliceAsBytes(got), e_y.buf.bytes()[0 .. ref.len * @sizeOf(f32)]);
            try expectClose(ref, got, 1e-3, 1e-3);
        }
    }
}

test "tune_nax_gpu: mqa_attn fwd+bwd parity (multi-batch, row_offset, duplicates, small dy, D=512)" {
    try metal_ctx.requireGpu();
    const ctx = try metal_ctx.default();
    try requireNax(ctx);
    try ensureCompiled(ctx);

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const MqaCase = struct {
        batches: usize,
        seq_len: usize,
        rows: usize,
        row_offset: usize,
        heads: usize,
        dim: usize,
        window: usize,
        n_ckv: usize,
        topk: usize,
        dy_scale: f32,
        inject_dups: bool,
    };
    const mqa_cases = [_]MqaCase{
        .{ .batches = 2, .seq_len = 6, .rows = 5, .row_offset = 3, .heads = 5, .dim = 17, .window = 4, .n_ckv = 4, .topk = 4, .dy_scale = 0.5, .inject_dups = true },
        .{ .batches = 1, .seq_len = 48, .rows = 48, .row_offset = 0, .heads = 32, .dim = 512, .window = 16, .n_ckv = 40, .topk = 20, .dy_scale = 1e-4, .inject_dups = false },
        .{ .batches = 2, .seq_len = 24, .rows = 30, .row_offset = 10, .heads = 36, .dim = 256, .window = 12, .n_ckv = 36, .topk = 16, .dy_scale = 0.3, .inject_dups = false },
    };

    const CaseData = struct {
        tc: MqaCase,
        mqa: tune_ops.Mqa,
        dy: []f32,
        y_ref: []f32,
        lse_ref: []f32,
        dq_ref: []f32,
        dkv_ref: []f32,
        dckv_ref: []f32,
        dsink_ref: []f32,
        err: ?anyerror = null,

        fn runCpu(self: *@This()) void {
            var loc_arena = std.heap.ArenaAllocator.init(testing.allocator);
            defer loc_arena.deinit();
            var cpu = tune_ops.Ops.init(loc_arena.allocator(), null) catch |e| {
                self.err = e;
                return;
            };
            defer cpu.deinit();
            cpu.sparseMqaAttnFwd(self.mqa, self.y_ref, self.lse_ref) catch |e| {
                self.err = e;
                return;
            };
            cpu.sparseMqaAttnBwd(self.mqa, self.y_ref, self.dy, self.lse_ref, .{
                .dq = self.dq_ref,
                .dkv = self.dkv_ref,
                .dckv = self.dckv_ref,
                .dsink = self.dsink_ref,
            }) catch |e| {
                self.err = e;
                return;
            };
        }
    };

    var data: [mqa_cases.len]CaseData = undefined;
    var threads: [mqa_cases.len]std.Thread = undefined;
    var spawned: usize = 0;
    defer for (threads[0..spawned]) |th| th.join();
    for (mqa_cases, 0..) |tc, ci| {
        const total = tc.batches * tc.seq_len;
        const q = try alloc.alloc(f32, tc.rows * tc.heads * tc.dim);
        const kv = try alloc.alloc(f32, total * tc.dim);
        const ckv = try alloc.alloc(f32, tc.batches * tc.n_ckv * tc.dim);
        const sel = try alloc.alloc(i32, tc.rows * tc.topk);
        const sink = try alloc.alloc(f32, tc.heads);
        const dy = try alloc.alloc(f32, q.len);
        fillRandF32(q, ci * 41 + 1, 0.8);
        fillRandF32(kv, ci * 41 + 2, 0.8);
        fillRandF32(ckv, ci * 41 + 3, 0.8);
        fillRandF32(sink, ci * 41 + 4, 0.5);
        fillRandF32(dy, ci * 41 + 5, tc.dy_scale);
        for (0..tc.rows) |r| {
            for (0..tc.topk) |j| {
                if (tc.inject_dups and j < 2) {
                    sel[r * tc.topk + j] = 0;
                } else if ((r + j) % 5 == 0) {
                    sel[r * tc.topk + j] = -1;
                } else {
                    sel[r * tc.topk + j] = @intCast((r * 7 + j * 3) % tc.n_ckv);
                }
            }
        }
        const dq_ref = try alloc.alloc(f32, q.len);
        const dkv_ref = try alloc.alloc(f32, kv.len);
        const dckv_ref = try alloc.alloc(f32, ckv.len);
        const dsink_ref = try alloc.alloc(f32, sink.len);
        @memset(dq_ref, 0.05 * tc.dy_scale);
        @memset(dkv_ref, -0.02 * tc.dy_scale);
        @memset(dckv_ref, 0.03 * tc.dy_scale);
        @memset(dsink_ref, 0.01 * tc.dy_scale);
        data[ci] = .{
            .tc = tc,
            .mqa = .{
                .q = q,
                .kv = kv,
                .ckv = ckv,
                .sel = sel,
                .sink = sink,
                .dim = tc.dim,
                .seq_len = tc.seq_len,
                .window = tc.window,
                .row_offset = tc.row_offset,
            },
            .dy = dy,
            .y_ref = try alloc.alloc(f32, q.len),
            .lse_ref = try alloc.alloc(f32, tc.rows * tc.heads),
            .dq_ref = dq_ref,
            .dkv_ref = dkv_ref,
            .dckv_ref = dckv_ref,
            .dsink_ref = dsink_ref,
        };
        threads[spawned] = std.Thread.spawn(.{}, CaseData.runCpu, .{&data[ci]}) catch {
            data[ci].runCpu();
            continue;
        };
        spawned += 1;
    }

    var y_gots: [mqa_cases.len][]f32 = undefined;
    var lse_gots: [mqa_cases.len][]f32 = undefined;
    for (data, 0..) |d_case, ci| {
        y_gots[ci] = try alloc.alloc(f32, d_case.mqa.q.len);
        lse_gots[ci] = try alloc.alloc(f32, d_case.tc.rows * d_case.tc.heads);
        try runMqaAttnFwd(ctx, d_case.mqa, y_gots[ci], lse_gots[ci]);
    }
    for (threads[0..spawned]) |th| th.join();
    spawned = 0;

    for (data, 0..) |d_case, ci| {
        if (d_case.err) |e| return e;
        try expectClose(d_case.y_ref, y_gots[ci], 2e-3, 2e-3);
        try expectClose(d_case.lse_ref, lse_gots[ci], 2e-3, 2e-3);

        const dq_got = try alloc.alloc(f32, d_case.mqa.q.len);
        const dkv_got = try alloc.alloc(f32, d_case.mqa.kv.len);
        const dckv_got = try alloc.alloc(f32, d_case.mqa.ckv.len);
        const dsink_got = try alloc.alloc(f32, d_case.mqa.sink.len);
        @memset(dq_got, 0.05 * d_case.tc.dy_scale);
        @memset(dkv_got, -0.02 * d_case.tc.dy_scale);
        @memset(dckv_got, 0.03 * d_case.tc.dy_scale);
        @memset(dsink_got, 0.01 * d_case.tc.dy_scale);

        try runMqaAttnBwd(ctx, d_case.mqa, d_case.y_ref, d_case.dy, d_case.lse_ref, .{
            .dq = dq_got,
            .dkv = dkv_got,
            .dckv = dckv_got,
            .dsink = dsink_got,
        });

        const atol = 2e-3 * @max(d_case.tc.dy_scale, 1e-4) * 2.0;
        try expectClose(d_case.dq_ref, dq_got, atol, 2e-3);
        try expectClose(d_case.dkv_ref, dkv_got, atol, 2e-3);
        try expectClose(d_case.dckv_ref, dckv_got, atol, 2e-3);
        try expectClose(d_case.dsink_ref, dsink_got, atol, 2e-3);
    }
}

test "bench_nax_gpu: M5 Ultra target workloads" {
    const run_bench = if (std.c.getenv("SUSHI_RUN_TUNE_BENCH")) |v| std.mem.eql(u8, std.mem.span(v), "1") else false;
    if (!run_bench) return error.SkipZigTest;
    try metal_ctx.requireGpu();
    var ctx = try metal_ctx.Ctx.init(testing.allocator);
    defer ctx.deinit();
    try requireNax(&ctx);
    try ensureCompiled(&ctx);

    const alloc = testing.allocator;

    // 1. 1 layer of 384 experts (24,576 total rows, d=5120, h=1536, pair1 2.75bpw -> n_hw=44)
    {
        const experts: usize = 384;
        const rows_per_e: u32 = 64;
        const total_rows: usize = experts * rows_per_e;
        const d: usize = 5120;
        const h: usize = 1536;
        const n_hw: usize = 44;
        const bank = tune_ops.Bank{ .experts = experts, .it = d / 16, .ot = h / 16, .n = n_hw, .order = .pair_major };
        const rate = fmt.kFromPackedDim(n_hw).?;
        const row = fmt.pair1Pair(rate).?;
        const spec = StqDecodeSpec{
            .experts = experts,
            .it = d / 16,
            .ot = h / 16,
            .n_hw = n_hw,
            .pair_major = true,
            .pair1 = true,
            .mask = bank.window.effectiveForRate(rate).mask(),
            .mult = row.mult,
            .rot = row.rot,
            .lo = row.mask0,
            .hi = row.mask1,
            .scale = @floatFromInt(row.scale),
        };

        const code_bytes = experts * (d / 16) * (h / 16) * n_hw * @sizeOf(u16);
        const e_codes = try ctx.allocTracked(code_bytes);
        defer ctx.releaseTracked(e_codes, code_bytes);
        @memset(e_codes.bytes()[0..@min(code_bytes, 4096)], 0x5A);

        const e_x = try ctx.allocTracked(total_rows * d * @sizeOf(f16));
        defer ctx.releaseTracked(e_x, total_rows * d * @sizeOf(f16));
        const e_y = try ctx.allocTracked(total_rows * d * @sizeOf(f32));
        defer ctx.releaseTracked(e_y, total_rows * d * @sizeOf(f32));

        var seg_starts: [experts + 1]u32 = undefined;
        var eids: [experts]u32 = undefined;
        for (0..experts) |i| {
            seg_starts[i] = @intCast(i * rows_per_e);
            eids[i] = @intCast(i);
        }
        seg_starts[experts] = @intCast(total_rows);
        const tmap = try buildRaggedTileMap(alloc, &seg_starts, 64);
        defer alloc.free(tmap);

        const e_eid = try ctx.acquirePooled(eids.len * @sizeOf(u32));
        defer ctx.releasePooled(e_eid);
        const e_ss = try ctx.acquirePooled(seg_starts.len * @sizeOf(u32));
        defer ctx.releasePooled(e_ss);
        const e_tm = try ctx.acquirePooled(tmap.len * @sizeOf(TileMapEntry));
        defer ctx.releasePooled(e_tm);
        @memcpy(e_eid.buf.bytes()[0 .. eids.len * @sizeOf(u32)], std.mem.sliceAsBytes(&eids));
        @memcpy(e_ss.buf.bytes()[0 .. seg_starts.len * @sizeOf(u32)], std.mem.sliceAsBytes(&seg_starts));
        @memcpy(e_tm.buf.bytes()[0 .. tmap.len * @sizeOf(TileMapEntry)], std.mem.sliceAsBytes(tmap));

        {
            const pass = ctx.begin();
            try encodeStqRagged(&ctx, pass, .{ .buffer = e_x, .offset = 0 }, .{ .buffer = e_codes, .offset = 0 }, .{ .buffer = e_eid.buf, .offset = 0 }, .{ .buffer = e_ss.buf, .offset = 0 }, .{ .buffer = e_tm.buf, .offset = 0 }, .{ .buffer = e_y, .offset = 0 }, spec, tmap.len, 64, false);
            try pass.commit().wait();
        }
        const iters: usize = 3;
        var t0 = std.Io.Clock.awake.now(std.Io.Threaded.global_single_threaded.io());
        for (0..iters) |_| {
            const pass = ctx.begin();
            try encodeStqRagged(&ctx, pass, .{ .buffer = e_x, .offset = 0 }, .{ .buffer = e_codes, .offset = 0 }, .{ .buffer = e_eid.buf, .offset = 0 }, .{ .buffer = e_ss.buf, .offset = 0 }, .{ .buffer = e_tm.buf, .offset = 0 }, .{ .buffer = e_y, .offset = 0 }, spec, tmap.len, 64, false);
            try pass.commit().wait();
        }
        const fwd_ms = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(std.Io.Threaded.global_single_threaded.io())).nanoseconds)) / (1e6 * @as(f64, iters));

        {
            const pass = ctx.begin();
            try encodeStqRagged(&ctx, pass, .{ .buffer = e_x, .offset = 0 }, .{ .buffer = e_codes, .offset = 0 }, .{ .buffer = e_eid.buf, .offset = 0 }, .{ .buffer = e_ss.buf, .offset = 0 }, .{ .buffer = e_tm.buf, .offset = 0 }, .{ .buffer = e_y, .offset = 0 }, spec, tmap.len, 64, true);
            try pass.commit().wait();
        }
        t0 = std.Io.Clock.awake.now(std.Io.Threaded.global_single_threaded.io());
        for (0..iters) |_| {
            const pass = ctx.begin();
            try encodeStqRagged(&ctx, pass, .{ .buffer = e_x, .offset = 0 }, .{ .buffer = e_codes, .offset = 0 }, .{ .buffer = e_eid.buf, .offset = 0 }, .{ .buffer = e_ss.buf, .offset = 0 }, .{ .buffer = e_tm.buf, .offset = 0 }, .{ .buffer = e_y, .offset = 0 }, spec, tmap.len, 64, true);
            try pass.commit().wait();
        }
        const bwd_ms = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(std.Io.Threaded.global_single_threaded.io())).nanoseconds)) / (1e6 * @as(f64, iters));

        std.debug.print("\n[BENCH] nax_stq_ragged (384e, 24576r, 5120x1536, pair1 2.75bpw): fwd={d:.2}ms bwd={d:.2}ms fwd+bwd={d:.2}ms\n", .{ fwd_ms, bwd_ms, fwd_ms + bwd_ms });
    }

    // 2. Teacher BF16 head (512 x 5120 x 129024) + Student F16 head (512 x 5120 x 129024)
    {
        const m: usize = 512;
        const k: usize = 5120;
        const n: usize = 129024;
        const w_bytes = n * k * @sizeOf(u16);
        const e_w = try ctx.allocTracked(w_bytes);
        defer ctx.releaseTracked(e_w, w_bytes);
        const e_xf32 = try ctx.allocTracked(m * k * @sizeOf(f32));
        defer ctx.releaseTracked(e_xf32, m * k * @sizeOf(f32));
        const e_xf16 = try ctx.allocTracked(m * k * @sizeOf(f16));
        defer ctx.releaseTracked(e_xf16, m * k * @sizeOf(f16));
        const e_y = try ctx.allocTracked(m * n * @sizeOf(f32));
        defer ctx.releaseTracked(e_y, m * n * @sizeOf(f32));

        {
            const pass = ctx.begin();
            try encodeDenseBf16Nt(&ctx, pass, .{ .buffer = e_xf32, .offset = 0 }, .{ .buffer = e_w, .offset = 0 }, .{ .buffer = e_y, .offset = 0 }, m, n, k, false);
            try pass.commit().wait();
        }
        const iters: usize = 3;
        var t0 = std.Io.Clock.awake.now(std.Io.Threaded.global_single_threaded.io());
        for (0..iters) |_| {
            const pass = ctx.begin();
            try encodeDenseBf16Nt(&ctx, pass, .{ .buffer = e_xf32, .offset = 0 }, .{ .buffer = e_w, .offset = 0 }, .{ .buffer = e_y, .offset = 0 }, m, n, k, false);
            try pass.commit().wait();
        }
        const bf16_ms = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(std.Io.Threaded.global_single_threaded.io())).nanoseconds)) / (1e6 * @as(f64, iters));

        {
            const pass = ctx.begin();
            try encodeLinearF16(&ctx, pass, .{ .buffer = e_xf16, .offset = 0 }, .{ .buffer = e_w, .offset = 0 }, .{ .buffer = e_y, .offset = 0 }, m, 1, k, n, false);
            try pass.commit().wait();
        }
        t0 = std.Io.Clock.awake.now(std.Io.Threaded.global_single_threaded.io());
        for (0..iters) |_| {
            const pass = ctx.begin();
            try encodeLinearF16(&ctx, pass, .{ .buffer = e_xf16, .offset = 0 }, .{ .buffer = e_w, .offset = 0 }, .{ .buffer = e_y, .offset = 0 }, m, 1, k, n, false);
            try pass.commit().wait();
        }
        const f16_ms = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(std.Io.Threaded.global_single_threaded.io())).nanoseconds)) / (1e6 * @as(f64, iters));

        std.debug.print("[BENCH] head (512x5120x129024): nax_dense_bf16_nt={d:.2}ms nax_linear_f16={d:.2}ms\n", .{ bf16_ms, f16_ms });
    }

    // 3. 1 layer MQA attn fwd + bwd (seq=4096, heads=32, dim=512, window=512, topk=2048, n_ckv=4096)
    {
        const seq: usize = 4096;
        const heads: usize = 32;
        const dim: usize = 512;
        const win: usize = 512;
        const topk: usize = 2048;
        const n_ckv: usize = 4096;
        const cfg = MqaConfig{
            .rows = seq,
            .heads = heads,
            .dim = dim,
            .seq_len = seq,
            .total_kv = seq,
            .n_ckv = n_ckv,
            .window = win,
            .topk = topk,
            .row_offset = 0,
            .scale = 1.0 / @sqrt(@as(f32, dim)),
        };
        const bsz = mqaBwdScratchSizes(cfg);

        const q_bytes = seq * heads * dim * @sizeOf(f32);
        const kv_bytes = seq * dim * @sizeOf(f32);
        const ckv_bytes = n_ckv * dim * @sizeOf(f32);
        const sel_bytes = seq * topk * @sizeOf(i32);
        const lse_bytes = seq * heads * @sizeOf(f32);

        const b_q = try ctx.allocTracked(q_bytes);
        defer ctx.releaseTracked(b_q, q_bytes);
        const b_kv = try ctx.allocTracked(kv_bytes);
        defer ctx.releaseTracked(b_kv, kv_bytes);
        const b_ckv = try ctx.allocTracked(ckv_bytes);
        defer ctx.releaseTracked(b_ckv, ckv_bytes);
        const b_sel = try ctx.allocTracked(sel_bytes);
        defer ctx.releaseTracked(b_sel, sel_bytes);
        const b_sink = try ctx.allocTracked(heads * @sizeOf(f32));
        defer ctx.releaseTracked(b_sink, heads * @sizeOf(f32));
        const b_y = try ctx.allocTracked(q_bytes);
        defer ctx.releaseTracked(b_y, q_bytes);
        const b_lse = try ctx.allocTracked(lse_bytes);
        defer ctx.releaseTracked(b_lse, lse_bytes);
        const b_dy = try ctx.allocTracked(q_bytes);
        defer ctx.releaseTracked(b_dy, q_bytes);
        const b_dq = try ctx.allocTracked(q_bytes);
        defer ctx.releaseTracked(b_dq, q_bytes);
        const b_dkv = try ctx.allocTracked(kv_bytes);
        defer ctx.releaseTracked(b_dkv, kv_bytes);
        const b_dckv = try ctx.allocTracked(ckv_bytes);
        defer ctx.releaseTracked(b_dckv, ckv_bytes);
        const b_dsink = try ctx.allocTracked(heads * @sizeOf(f32));
        defer ctx.releaseTracked(b_dsink, heads * @sizeOf(f32));

        // Populate realistic causal sparse topk selections distributed across [0, r]
        const sel_slice = std.mem.bytesAsSlice(i32, @as([]align(4) u8, @alignCast(b_sel.bytes()[0..sel_bytes])));
        for (0..seq) |r| {
            const avail = @min(r + 1, n_ckv);
            const start_k = if (avail > topk) avail - topk else 0;
            for (0..topk) |j| {
                sel_slice[r * topk + j] = if (j < avail) @intCast(start_k + j) else -1;
            }
        }
        @memset(b_q.bytes()[0..q_bytes], 0);
        @memset(b_kv.bytes()[0..kv_bytes], 0);
        @memset(b_ckv.bytes()[0..ckv_bytes], 0);
        @memset(b_sink.bytes()[0 .. heads * @sizeOf(f32)], 0);
        @memset(b_dy.bytes()[0..q_bytes], 0);

        const s_qh = try ctx.allocTracked(bsz.q_h_bytes);
        defer ctx.releaseTracked(s_qh, bsz.q_h_bytes);
        const s_dyh = try ctx.allocTracked(bsz.dy_h_bytes);
        defer ctx.releaseTracked(s_dyh, bsz.dy_h_bytes);
        const s_kvh = try ctx.allocTracked(bsz.kv_h_bytes);
        defer ctx.releaseTracked(s_kvh, bsz.kv_h_bytes);
        const s_ckvh = try ctx.allocTracked(bsz.ckv_h_bytes);
        defer ctx.releaseTracked(s_ckvh, bsz.ckv_h_bytes);
        const s_ctr = try ctx.allocTracked(bsz.centers_bytes);
        defer ctx.releaseTracked(s_ctr, bsz.centers_bytes);
        const s_dys = try ctx.allocTracked(bsz.dy_scale_bytes);
        defer ctx.releaseTracked(s_dys, bsz.dy_scale_bytes);
        const s_dsp = try ctx.allocTracked(bsz.dsink_partial_bytes);
        defer ctx.releaseTracked(s_dsp, bsz.dsink_partial_bytes);
        const s_dbm = try ctx.allocTracked(bsz.dy_block_max_bytes);
        defer ctx.releaseTracked(s_dbm, bsz.dy_block_max_bytes);
        const s_gs = try ctx.allocTracked(bsz.g_scale_bytes);
        defer ctx.releaseTracked(s_gs, bsz.g_scale_bytes);
        const s_bm = try ctx.allocTracked(bsz.block_masks_bytes);
        defer ctx.releaseTracked(s_bm, bsz.block_masks_bytes);
        const s_dl = try ctx.allocTracked(bsz.dup_list_bytes);
        defer ctx.releaseTracked(s_dl, bsz.dup_list_bytes);
        const s_dc = try ctx.allocTracked(bsz.dup_count_bytes);
        defer ctx.releaseTracked(s_dc, bsz.dup_count_bytes);

        const fwd_bufs = MqaFwdBufs{
            .q = .{ .buffer = b_q, .offset = 0 },
            .kv = .{ .buffer = b_kv, .offset = 0 },
            .ckv = .{ .buffer = b_ckv, .offset = 0 },
            .sel = .{ .buffer = b_sel, .offset = 0 },
            .sink = .{ .buffer = b_sink, .offset = 0 },
            .y = .{ .buffer = b_y, .offset = 0 },
            .lse = .{ .buffer = b_lse, .offset = 0 },
            .q_h = .{ .buffer = s_qh, .offset = 0 },
            .kv_h = .{ .buffer = s_kvh, .offset = 0 },
            .ckv_h = .{ .buffer = s_ckvh, .offset = 0 },
        };
        const bwd_bufs = MqaBwdBufs{
            .q = .{ .buffer = b_q, .offset = 0 },
            .kv = .{ .buffer = b_kv, .offset = 0 },
            .ckv = .{ .buffer = b_ckv, .offset = 0 },
            .sel = .{ .buffer = b_sel, .offset = 0 },
            .sink = .{ .buffer = b_sink, .offset = 0 },
            .y = .{ .buffer = b_y, .offset = 0 },
            .lse = .{ .buffer = b_lse, .offset = 0 },
            .dy = .{ .buffer = b_dy, .offset = 0 },
            .dq = .{ .buffer = b_dq, .offset = 0 },
            .dkv = .{ .buffer = b_dkv, .offset = 0 },
            .dckv = .{ .buffer = b_dckv, .offset = 0 },
            .dsink = .{ .buffer = b_dsink, .offset = 0 },
            .q_h = .{ .buffer = s_qh, .offset = 0 },
            .dy_h = .{ .buffer = s_dyh, .offset = 0 },
            .kv_h = .{ .buffer = s_kvh, .offset = 0 },
            .ckv_h = .{ .buffer = s_ckvh, .offset = 0 },
            .centers = .{ .buffer = s_ctr, .offset = 0 },
            .dy_scale = .{ .buffer = s_dys, .offset = 0 },
            .dsink_partial = .{ .buffer = s_dsp, .offset = 0 },
            .dy_block_max = .{ .buffer = s_dbm, .offset = 0 },
            .g_scale = .{ .buffer = s_gs, .offset = 0 },
            .block_masks = .{ .buffer = s_bm, .offset = 0 },
            .dup_list = .{ .buffer = s_dl, .offset = 0 },
            .dup_count = .{ .buffer = s_dc, .offset = 0 },
        };

        {
            const pass = ctx.begin();
            try encodeMqaAttnFwd(&ctx, pass, fwd_bufs, cfg);
            try pass.commit().wait();
        }
        const iters: usize = 3;
        var t0 = std.Io.Clock.awake.now(std.Io.Threaded.global_single_threaded.io());
        for (0..iters) |_| {
            const pass = ctx.begin();
            try encodeMqaAttnFwd(&ctx, pass, fwd_bufs, cfg);
            try pass.commit().wait();
        }
        const mqa_fwd_ms = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(std.Io.Threaded.global_single_threaded.io())).nanoseconds)) / (1e6 * @as(f64, iters));

        {
            const pass = ctx.begin();
            try encodeMqaAttnBwd(&ctx, pass, bwd_bufs, cfg);
            try pass.commit().wait();
        }
        t0 = std.Io.Clock.awake.now(std.Io.Threaded.global_single_threaded.io());
        for (0..iters) |_| {
            const pass = ctx.begin();
            try encodeMqaAttnBwd(&ctx, pass, bwd_bufs, cfg);
            try pass.commit().wait();
        }
        const mqa_bwd_ms = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(std.Io.Threaded.global_single_threaded.io())).nanoseconds)) / (1e6 * @as(f64, iters));

        std.debug.print("[BENCH] nax_mqa_attn (seq=4096, H=32, D=512, W=512, topk=2048): fwd={d:.2}ms bwd={d:.2}ms\n", .{ mqa_fwd_ms, mqa_bwd_ms });
    }
}

test "tune_host: tune_nax MQA backward duplicate-list capacity scales dynamically without 1<<20 cap and detects overflow (CPU-only)" {
    const cfg_large = MqaConfig{
        .rows = 4096,
        .heads = 32,
        .dim = 512,
        .seq_len = 4096,
        .total_kv = 4096,
        .n_ckv = 4096,
        .window = 512,
        .topk = 2048,
        .row_offset = 0,
        .scale = 1.0 / @sqrt(@as(f32, 512)),
    };
    const expected_dups: u32 = 4096 * 2047;
    try std.testing.expect(expected_dups > (1 << 20));
    try std.testing.expectEqual(expected_dups, try mqaBwdMaxDups(cfg_large));
    const sz_large = mqaBwdScratchSizes(cfg_large);
    try std.testing.expectEqual(@as(usize, expected_dups) * 2 * @sizeOf(u32), sz_large.dup_list_bytes);

    // No duplicates possible when topk <= 1 or n_ckv == 0.
    var cfg_no_dups = cfg_large;
    cfg_no_dups.topk = 1;
    try std.testing.expectEqual(@as(u32, 0), try mqaBwdMaxDups(cfg_no_dups));
    try std.testing.expectEqual(@as(usize, 16), mqaBwdScratchSizes(cfg_no_dups).dup_list_bytes);
    cfg_no_dups.topk = 2048;
    cfg_no_dups.n_ckv = 0;
    try std.testing.expectEqual(@as(u32, 0), try mqaBwdMaxDups(cfg_no_dups));

    // Overflow beyond u32 max returns error.Overflow cleanly.
    var cfg_ovf = cfg_large;
    cfg_ovf.rows = 1_000_000;
    cfg_ovf.topk = 10_000;
    try expectError(error.Overflow, mqaBwdMaxDups(cfg_ovf));
}

test "tune_host: tune_nax MQA backward mask_words checks u32 overflow cleanly (CPU-only)" {
    const cfg_ok = MqaConfig{
        .rows = 4096,
        .heads = 32,
        .dim = 512,
        .seq_len = 4096,
        .total_kv = 4096,
        .n_ckv = 4096,
        .window = 512,
        .topk = 2048,
        .row_offset = 0,
        .scale = 1.0 / @sqrt(@as(f32, 512)),
    };
    try std.testing.expectEqual(@as(u32, 4096 * 128), try mqaBwdMaskWords(cfg_ok));

    var cfg_none = cfg_ok;
    cfg_none.topk = 0;
    try std.testing.expectEqual(@as(u32, 0), try mqaBwdMaskWords(cfg_none));
    cfg_none.topk = 2048;
    cfg_none.n_ckv = 0;
    try std.testing.expectEqual(@as(u32, 0), try mqaBwdMaskWords(cfg_none));

    // rows * ckvBlocks() = 1_000_000 * 6250 = 6.25e9 > maxInt(u32) -> error.Overflow.
    var cfg_ovf = cfg_ok;
    cfg_ovf.rows = 1_000_000;
    cfg_ovf.n_ckv = 200_000;
    try expectError(error.Overflow, mqaBwdMaskWords(cfg_ovf));

    // Overflow-safe ckvBlocks() at maxInt(u32) never wraps n_ckv + 31.
    var cfg_max = cfg_ok;
    cfg_max.rows = 1;
    cfg_max.n_ckv = std.math.maxInt(u32);
    try std.testing.expectEqual(@as(u32, (std.math.maxInt(u32) / 32) + 1), cfg_max.ckvBlocks());
    try std.testing.expectEqual(@as(u32, (std.math.maxInt(u32) / 32) + 1), try mqaBwdMaskWords(cfg_max));
    cfg_max.rows = 64;
    try expectError(error.Overflow, mqaBwdMaskWords(cfg_max));
}
