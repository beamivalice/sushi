//! Flash-Next (Qwen3-VL) vision tower + preprocessing math for sushi.
//!
//! Mirrors mlx-vlm `qwen3_vl/vision.py` (the ViT) and `qwen3_vl/processing_qwen3_vl.py`
//! (`_smart_resize_image`). This file currently holds the pure preprocessing math
//! (`smartResizeImage`); the MLX ViT encoder (`QwenVision`) lands alongside it and
//! is dispatched from `vision.VisionEncoder` when `config.qwen_vision` is set.
//!
//! Image tokens per image = `(grid_h/merge) * (grid_w/merge)` where
//! `grid_h = resized_H/patch`, `grid_w = resized_W/patch` — a DYNAMIC count.

const std = @import("std");
const mlx = @import("../tensor.zig");
const core = @import("../tensor/core.zig");
const plan_api = @import("../tensor/plan/plan_api.zig");
const probe_driver = @import("../tensor/plan/probe_driver.zig");
const catalog_mod = @import("../checkpoint_catalog.zig");
const expert_io = @import("../expert_io_types.zig");
const model_mod = @import("../model.zig");
const model_parse = @import("../model_parse.zig");
const model_weights = @import("../model_weights.zig");
const ModelConfig = model_mod.ModelConfig;
const Weights = model_weights.Weights;
const log = @import("../log.zig");
const common = @import("../vision_common.zig");
const io_util = @import("../io_util.zig");
const expectError = @import("../test_expect.zig").expectError;

// ─────────────────────────────────────────────────────────────────────────────
/// Transient GPU bytes one image's encode needs on top of the resident tower, at
/// `n_patches` patches. The stream is evaluated per block, so the peak is one block's. On Sushi Cooler it is the
/// bytes the engine's pool keeps for it (`EngineHeld.kept`) and `bills.BILL_MARGIN_BYTES`. On MLX the lazy graph
/// keeps many chunks' score sheets until a block is evaluated, so its bill stays fitted to the whole f32 sheet
/// (heads x N^2) and its row activations, >= 25% over the measured peak (`qwen vision ubench`).
pub fn encodeScratchBytes(config: *const ModelConfig, n_patches: u64) u64 {
    return scratchOf(Widths.of(config), ATTN_QUERY_ROWS, n_patches);
}

/// Query rows one attention step scores at a time: a block holds [heads, rows, N] score sheets, never [heads, N, N].
pub const ATTN_QUERY_ROWS: u32 = 512;

const Widths = struct {
    heads: u64,
    head_dim: u64,
    hidden: u64,
    intermediate: u64,

    fn of(config: *const ModelConfig) Widths {
        return .{ .heads = config.qv_heads, .head_dim = config.qv_head_dim, .hidden = config.qv_hidden, .intermediate = config.qv_intermediate };
    }
};

fn scratchOf(w: Widths, attn_rows: u64, n_patches: u64) u64 {
    return if (n_patches == 0) 0 else EngineHeld.of(w, attn_rows, n_patches).kept() + @import("../billing/policy.zig").BILL_MARGIN_BYTES;
}

/// The engine's pool at an encode's two peaks, each buffer at its size class.
const EngineHeld = struct {
    /// An attention step: the residual, its norm, qkv, roped q and k, f32 q, k and v, the rope tables, the chunks'
    /// outputs so far and two [heads, rows, N] sheets.
    attention: u64,
    /// The MLP's tanh GELU: the residual, its norm, the rope tables, and fc1 with its eight temporaries.
    mlp: u64,
    /// fc1 and the GELU's temporaries and scalars: the MLP's buffers of a size the attention has none of.
    mlp_own: u64,

    fn of(w: Widths, attn_rows: u64, n: u64) EngineHeld {
        const P = @import("../tensor/pool_class.zig").poolBytes;
        const rows = @min(attn_rows, n);
        const chunks = (n + rows - 1) / rows;
        const rope = 2 * P(2 * n * w.head_dim);
        const block_rows = 4 * P(2 * n * w.hidden) + P(6 * n * w.hidden) + 3 * P(4 * n * w.hidden) + rope + P(4);
        const out = P(2 * w.heads * rows * w.head_dim);
        const last = n - (chunks - 1) * rows;
        const mlp_own = 9 * P(2 * n * w.intermediate) + 5 * P(2);
        return .{
            // The last chunk holds the most outputs; the one before it holds whole sheets when the last is short.
            .attention = block_rows + @max((chunks - 1) * out + 2 * P(4 * w.heads * last * n), (chunks -| 2) * out + 2 * P(4 * w.heads * rows * n)),
            .mlp = 2 * P(2 * n * w.hidden) + rope + mlp_own,
            .mlp_own = mlp_own,
        };
    }

    /// What the pool keeps across blocks: the attention's buffers and the MLP's own beside them, so a block allocates
    /// nothing anew. A cap at either peak alone evicts the other's buffers every block and makes them again.
    fn kept(self: EngineHeld) u64 {
        return self.attention + self.mlp_own;
    }
};

// Qwen3-VL ViT encoder. Mirrors mlx-vlm qwen3_vl/vision.py for a SINGLE still
// image (grid_thw = [[1, grid_h, grid_w]]): full bidirectional attention over all
// patches (cu_seqlens trivial), no windowing, no DeepStack. Packs ship the tower
// bf16; `init` requantizes its big matrices to affine 8-bit (`quantGroupAtLoad`).
//
// forward(patches [N, C*tps*ps*ps], grid_h, grid_w) → [1, N/merge², out_hidden].
// `patches` is the processor's `pixel_values`, already in merge-block token order
// with feature layout [C, tps, py, px] (see _process_one). The text trunk then
// splices these embeddings at the image-pad token positions.
// ─────────────────────────────────────────────────────────────────────────────

const QBlock = struct {
    norm1_w: mlx.mlx_array,
    norm1_b: mlx.mlx_array,
    norm2_w: mlx.mlx_array,
    norm2_b: mlx.mlx_array,
    qkv_w: mlx.mlx_array,
    qkv_b: mlx.mlx_array,
    proj_w: mlx.mlx_array,
    proj_b: mlx.mlx_array,
    fc1_w: mlx.mlx_array,
    fc1_b: mlx.mlx_array,
    fc2_w: mlx.mlx_array,
    fc2_b: mlx.mlx_array,
    /// A matrix the load requantized: its codes, and `*_w` is then an empty handle.
    qkv_q: ?common.AffineLinear = null,
    proj_q: ?common.AffineLinear = null,
    fc1_q: ?common.AffineLinear = null,
    fc2_q: ?common.AffineLinear = null,

    fn release(self: *QBlock) void {
        for ([_]*?common.AffineLinear{ &self.qkv_q, &self.proj_q, &self.fc1_q, &self.fc2_q }) |q| {
            if (q.*) |*codes| codes.deinit();
            q.* = null;
        }
    }

    fn releaseDry(self: *QBlock) void {
        for ([_]*mlx.mlx_array{
            &self.norm1_w, &self.norm1_b, &self.norm2_w, &self.norm2_b,
            &self.qkv_w,   &self.qkv_b,   &self.proj_w,  &self.proj_b,
            &self.fc1_w,   &self.fc1_b,   &self.fc2_w,   &self.fc2_b,
        }) |a| {
            if (a.ctx != null) {
                _ = mlx.mlx_array_free(a.*);
                a.* = .{ .ctx = null };
            }
        }
    }
};

/// The bf16 tower matrices a load requantizes to affine 8-bit, by pack key. The group is 128 where the input width
/// divides by 128, else 64; a width of neither (the MLP's `fc2`, 4304 wide) stays bf16. The patch embedding (a Conv3d),
/// position table, norms and biases are not matrices of the blocks and merger.
pub fn quantGroupAtLoad(key: []const u8, bf16: bool, shape: []const u64) ?u32 {
    if (!bf16 or shape.len != 2) return null;
    const rest = for (VISION_PREFIXES) |prefix| {
        if (std.mem.startsWith(u8, key, prefix)) break key[prefix.len..];
    } else return null;
    const matrix = for ([_][]const u8{ "merger.linear_fc1.weight", "merger.linear_fc2.weight" }) |m| {
        if (std.mem.eql(u8, rest, m)) break true;
    } else blk: {
        const block = "blocks.";
        if (!std.mem.startsWith(u8, rest, block)) break :blk false;
        const dot = std.mem.indexOfScalarPos(u8, rest, block.len, '.') orelse break :blk false;
        _ = std.fmt.parseUnsigned(u32, rest[block.len..dot], 10) catch break :blk false;
        for ([_][]const u8{ "attn.qkv.weight", "attn.proj.weight", "mlp.linear_fc1.weight", "mlp.linear_fc2.weight" }) |tail|
            if (std.mem.eql(u8, rest[dot + 1 ..], tail)) break :blk true;
        break :blk false;
    };
    if (!matrix) return null;
    if (shape[1] % 128 == 0) return 128;
    if (shape[1] % 64 == 0) return 64;
    return null;
}

/// What the tower's load did: the matrices it requantized, their bytes before and after.
const Load = struct {
    allocator: std.mem.Allocator,
    s: mlx.mlx_stream,
    to_own: *std.ArrayList(mlx.mlx_array),
    linears: u32 = 0,
    g64: u32 = 0,
    bf16_bytes: u64 = 0,
    quant_bytes: u64 = 0,
    keep: bool = false,

    /// Requantizes the bf16 matrix `w` (pack key `key`) when the rule asks, frees its copy from `weights`,
    /// and queues the affine outputs for a single batch slab move (`ownInPlaceBatch` / `ownInPlaceBatchUnpinned`).
    fn requantize(self: *Load, weights: *Weights, key: []const u8, w: *mlx.mlx_array, q: *?common.AffineLinear) !void {
        if (q.* != null or w.ctx == null) return;
        const shape = mlx.getShape(w.*);
        if (shape.len != 2 or mlx.mlx_array_dtype(w.*) != .bfloat16) return;
        const dims = [2]u64{ @intCast(shape[0]), @intCast(shape[1]) };
        const group = quantGroupAtLoad(key, true, &dims) orelse return;
        if (self.keep) {
            self.bf16_bytes += 2 * dims[0] * dims[1];
            return;
        }
        q.* = try common.requantize(w.*, group, self.s);
        if (q.*) |lin| {
            try self.to_own.appendSlice(self.allocator, &.{ lin.w, lin.scales, lin.biases });
        }
        if (weights.take(key)) |stored| _ = mlx.mlx_array_free(stored);
        w.* = .{ .ctx = null };
        self.linears += 1;
        if (group == 64) self.g64 += 1;
        self.bf16_bytes += 2 * dims[0] * dims[1];
        self.quant_bytes += common.quantizedBytes(dims[0], dims[1], group);
    }
};

/// Options controlling `QwenVision.initWithOptions`.
pub const InitOptions = struct {
    quantize: bool = true,
    /// Dynamic on-demand attach: runs requantize + optional `patch_embed` transpose inside
    /// `core.widePhase()` + `core.uncapped()` and packs all outputs into unpinned slabs via
    /// `model_weights.ownInPlaceBatchUnpinned(...)` (0 `mlock` calls, 0 pool bytes stranded).
    unpinned: bool = false,
    /// When false (dynamic attach after load seal), does not unseal Cooler so late PSOs stay forbidden.
    allow_unseal: bool = true,
};

const PreQuantMap = std.StringHashMap(common.AffineLinear);

/// Maximum BF16 source chunk read concurrently during dynamic affine-8 attach so physical peak
/// stays at or below `visionAttachBytes` (~639 MB including transient `merger.fc1`, never ~900+ MB).
const DYNAMIC_REQUANT_CHUNK_BYTES: u64 = 32 << 20;

/// Pool-billing ownership for a `QwenVision` encode on Sushi Cooler:
/// - `.self_billed`: `forwardWithBilling` installs and lifts its own `scratchOf` pool cap when not planned.
/// - `.caller_billed`: caller already installed a whole-encode pool budget around the encode (so `forwardWithBilling`
///   neither overwrites nor prematurely lifts the caller's cap).
pub const BillingMode = enum {
    self_billed,
    caller_billed,

    pub inline fn capsPool(self: BillingMode, own: bool, planned: bool) bool {
        return own and self == .self_billed and !planned;
    }
};

pub const QwenVision = struct {
    s: mlx.mlx_stream,
    /// The tower runs on Sushi Cooler, the engine of our own.
    own: bool = false,
    /// Zero-byte dry phantom tower used only for load-time `planRecord` + cold PSO warmup.
    is_dry: bool = false,
    allocator: std.mem.Allocator,
    /// Evaluate the stream after every block and the output at the end, so one
    /// block's buffers are the encode's peak (`encodeScratchBytes`).
    eval_per_block: bool = true,
    /// `ATTN_QUERY_ROWS`; a test lowers it to take several chunks on a small image.
    attn_rows: u32 = ATTN_QUERY_ROWS,

    depth: u32,
    hidden: u32,
    heads: u32,
    head_dim: u32,
    intermediate: u32,
    merge: u32,
    num_grid_per_side: u32, // = sqrt(num_position_embeddings), e.g. 48
    out_hidden: u32,
    rope_theta: f64 = 10000.0, // VisionRotaryEmbedding default

    patch_w: mlx.mlx_array, // [hidden, C*tps*ps*ps] (transposed from conv layout)
    patch_b: mlx.mlx_array, // [hidden]
    pos_embed: mlx.mlx_array, // [num_position_embeddings, hidden]
    blocks: []QBlock,
    merger_norm_w: mlx.mlx_array,
    merger_norm_b: mlx.mlx_array,
    merger_fc1_w: mlx.mlx_array,
    merger_fc1_b: mlx.mlx_array,
    merger_fc2_w: mlx.mlx_array,
    merger_fc2_b: mlx.mlx_array,
    merger_fc1_q: ?common.AffineLinear = null,
    merger_fc2_q: ?common.AffineLinear = null,
    /// Backing vision-only unpinned weights owned by dynamically attached towers (freed in `deinit()`).
    owned_weights: ?Weights = null,

    /// The serving tower: its big bf16 matrices are requantized to affine 8-bit and their copies leave `weights`.
    pub fn init(allocator: std.mem.Allocator, config: ModelConfig, weights: *Weights) !QwenVision {
        return initWith(allocator, config, weights, !common.shared().vision_bf16);
    }

    /// `quantize` false keeps every matrix bf16 (parity tests against the reference).
    pub fn initWith(allocator: std.mem.Allocator, config: ModelConfig, weights: *Weights, quantize: bool) !QwenVision {
        return initWithOptions(allocator, config, weights, .{ .quantize = quantize });
    }

    /// Full initialization supporting both resident pinned loading and dynamic unpinned loading
    /// (`core.widePhase()` + `core.uncapped()` + `model_weights.ownInPlaceBatchUnpinned`).
    pub fn initWithOptions(allocator: std.mem.Allocator, config: ModelConfig, weights: *Weights, opts: InitOptions) !QwenVision {
        return initFromLoaded(allocator, config, weights, null, opts);
    }

    fn initFromLoaded(
        allocator: std.mem.Allocator,
        config: ModelConfig,
        weights: *Weights,
        prequant: ?*PreQuantMap,
        opts: InitOptions,
    ) !QwenVision {
        // The tower runs on Sushi Cooler: every op below takes the engine's stream.
        const own = true;
        if (!mlx.engine.isEnabled()) return error.EngineNotEnabled;
        // The requantization's kernels are this load's to make on resident load; dynamic attach stays sealed.
        const making = if (opts.allow_unseal) @import("../arch/handle.zig").making(own) else null;
        defer if (making) |seal| seal.end();
        const s = mlx.engine.stream();
        var buf: [256]u8 = undefined;
        var kbuf: [256]u8 = undefined;

        const prefix = resolveVisionPrefix(weights) orelse {
            log.warn("MISSING QWEN VISION WEIGHT: {s}patch_embed.proj.weight\n", .{VISION_PREFIXES[0]});
            return error.MissingVisionWeights;
        };
        log.info("[vision] qwen tower prefix: {s}\n", .{prefix});

        const must = struct {
            fn f(w: *const Weights, b: *[256]u8, name: []const u8) !mlx.mlx_array {
                return getWeightLocal(w, b, name) orelse {
                    log.warn("MISSING QWEN VISION WEIGHT: {s}\n", .{name});
                    return error.MissingVisionWeights;
                };
            }
        }.f;

        const takePreQuant = struct {
            fn f(pq_opt: ?*PreQuantMap, w: *const Weights, b: *[256]u8, name: []const u8, out_q: *?common.AffineLinear) !mlx.mlx_array {
                if (pq_opt) |pq| {
                    if (pq.fetchRemove(name)) |kv| {
                        pq.allocator.free(kv.key);
                        out_q.* = kv.value;
                        return .{ .ctx = null };
                    }
                }
                out_q.* = null;
                return must(w, b, name);
            }
        }.f;

        var to_own: std.ArrayList(mlx.mlx_array) = .empty;
        defer to_own.deinit(allocator);

        const wide = if (opts.unpinned) core.widePhase() else null;
        defer if (wide) |w| w.end();
        const unc = if (opts.unpinned) core.uncapped() else null;
        defer if (unc) |u| core.capped(u);

        // patch_embed.proj.weight is a Conv3d whose STORED axis order is the
        // converter's choice. Either way it ends flattened to
        // [out, Cin*kT*ps*ps], matching the processor's [C, tps, py, px]
        // pixel_values feature order — a full-window Conv3d as a plain Linear.
        const conv_w = try must(weights, &buf, fmtKey(&kbuf, prefix, "patch_embed.proj.weight"));
        const cw_shape = mlx.getShape(conv_w);
        std.debug.assert(cw_shape.len == 5);
        const out_c = cw_shape[0];
        const flat_in = cw_shape[1] * cw_shape[2] * cw_shape[3] * cw_shape[4];
        const layout = patchProjLayout(cw_shape, config.qv_temporal_patch, config.qv_patch) orelse {
            log.warn("QWEN VISION: unreadable patch_embed.proj.weight shape (tps={d}, ps={d})\n", .{ config.qv_temporal_patch, config.qv_patch });
            return error.MissingVisionWeights;
        };
        log.info("[vision] qwen patch_embed layout: {s}\n", .{@tagName(layout)});
        var patch_w = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(patch_w);
        {
            const flat_shape = [_]c_int{ out_c, flat_in };
            switch (layout) {
                .channels_last => {
                    const perm = [_]c_int{ 0, 4, 1, 2, 3 }; // [out,kT,ps,ps,C] → [out,C,kT,ps,ps]
                    var transposed = mlx.mlx_array_new();
                    defer _ = mlx.mlx_array_free(transposed);
                    try mlx.check(mlx.mlx_transpose_axes(&transposed, conv_w, &perm, 5, s));
                    try mlx.check(mlx.mlx_reshape(&patch_w, transposed, &flat_shape, 2, s));
                    // The flattened copy replaces the stored weight, which the resident bill names once.
                    try mlx.check(mlx.mlx_array_eval(patch_w));
                    try to_own.append(allocator, patch_w);
                    if (weights.take(fmtKey(&kbuf, prefix, "patch_embed.proj.weight"))) |stored| _ = mlx.mlx_array_free(stored);
                },
                // Already [out, C, kT, ps, ps] — flatten as-is.
                .channels_first => try mlx.check(mlx.mlx_reshape(&patch_w, conv_w, &flat_shape, 2, s)),
            }
        }
        const patch_b = try must(weights, &buf, fmtKey(&kbuf, prefix, "patch_embed.proj.bias"));
        const pos_embed = try must(weights, &buf, fmtKey(&kbuf, prefix, "pos_embed.weight"));

        const depth = config.qv_depth;
        var blocks = try allocator.alloc(QBlock, depth);
        var built_blocks: usize = 0;
        errdefer {
            for (blocks[0..built_blocks]) |*blk| blk.release();
            allocator.free(blocks);
        }
        for (0..depth) |i| {
            var blk = QBlock{
                .norm1_w = try must(weights, &buf, fmtLayer(&buf, prefix, i, "norm1.weight")),
                .norm1_b = try must(weights, &buf, fmtLayer(&buf, prefix, i, "norm1.bias")),
                .norm2_w = try must(weights, &buf, fmtLayer(&buf, prefix, i, "norm2.weight")),
                .norm2_b = try must(weights, &buf, fmtLayer(&buf, prefix, i, "norm2.bias")),
                .qkv_w = .{ .ctx = null },
                .qkv_b = try must(weights, &buf, fmtLayer(&buf, prefix, i, "attn.qkv.bias")),
                .proj_w = .{ .ctx = null },
                .proj_b = try must(weights, &buf, fmtLayer(&buf, prefix, i, "attn.proj.bias")),
                .fc1_w = .{ .ctx = null },
                .fc1_b = try must(weights, &buf, fmtLayer(&buf, prefix, i, "mlp.linear_fc1.bias")),
                .fc2_w = .{ .ctx = null },
                .fc2_b = try must(weights, &buf, fmtLayer(&buf, prefix, i, "mlp.linear_fc2.bias")),
            };
            errdefer blk.release();
            blk.qkv_w = try takePreQuant(prequant, weights, &buf, fmtLayer(&kbuf, prefix, i, "attn.qkv.weight"), &blk.qkv_q);
            blk.proj_w = try takePreQuant(prequant, weights, &buf, fmtLayer(&kbuf, prefix, i, "attn.proj.weight"), &blk.proj_q);
            blk.fc1_w = try takePreQuant(prequant, weights, &buf, fmtLayer(&kbuf, prefix, i, "mlp.linear_fc1.weight"), &blk.fc1_q);
            blk.fc2_w = try takePreQuant(prequant, weights, &buf, fmtLayer(&kbuf, prefix, i, "mlp.linear_fc2.weight"), &blk.fc2_q);
            blocks[i] = blk;
            built_blocks = i + 1;
        }

        var merger_fc1_q: ?common.AffineLinear = null;
        errdefer if (merger_fc1_q) |*q| q.deinit();
        var merger_fc2_q: ?common.AffineLinear = null;
        errdefer if (merger_fc2_q) |*q| q.deinit();

        const merger_norm_w = try must(weights, &buf, fmtKey(&kbuf, prefix, "merger.norm.weight"));
        const merger_norm_b = try must(weights, &buf, fmtKey(&kbuf, prefix, "merger.norm.bias"));
        const merger_fc1_w = try takePreQuant(prequant, weights, &buf, fmtKey(&kbuf, prefix, "merger.linear_fc1.weight"), &merger_fc1_q);
        const merger_fc1_b = try must(weights, &buf, fmtKey(&kbuf, prefix, "merger.linear_fc1.bias"));
        const merger_fc2_w = try takePreQuant(prequant, weights, &buf, fmtKey(&kbuf, prefix, "merger.linear_fc2.weight"), &merger_fc2_q);
        const merger_fc2_b = try must(weights, &buf, fmtKey(&kbuf, prefix, "merger.linear_fc2.bias"));

        var self = QwenVision{
            .s = s,
            .own = own,
            .allocator = allocator,
            .depth = depth,
            .hidden = config.qv_hidden,
            .heads = config.qv_heads,
            .head_dim = config.qv_head_dim,
            .intermediate = config.qv_intermediate,
            .merge = config.qv_merge,
            .num_grid_per_side = @intFromFloat(@sqrt(@as(f64, @floatFromInt(config.qv_num_pos_emb)))),
            .out_hidden = config.qv_out_hidden,
            .patch_w = patch_w,
            .patch_b = patch_b,
            .pos_embed = pos_embed,
            .blocks = blocks,
            .merger_norm_w = merger_norm_w,
            .merger_norm_b = merger_norm_b,
            .merger_fc1_w = merger_fc1_w,
            .merger_fc1_b = merger_fc1_b,
            .merger_fc2_w = merger_fc2_w,
            .merger_fc2_b = merger_fc2_b,
            .merger_fc1_q = merger_fc1_q,
            .merger_fc2_q = merger_fc2_q,
        };
        // Ownership of `merger_fc*_q` moved into `self`; prevent double-free on errdefer below.
        merger_fc1_q = null;
        merger_fc2_q = null;
        built_blocks = 0;
        errdefer self.release();

        if (opts.quantize or common.shared().vision_bf16) {
            var ld: Load = .{ .allocator = allocator, .s = s, .to_own = &to_own, .keep = !opts.quantize };
            var clock = io_util.Stopwatch.init(std.Io.Threaded.global_single_threaded.io());
            for (self.blocks, 0..) |*blk, i| {
                try ld.requantize(weights, fmtLayer(&kbuf, prefix, i, "attn.qkv.weight"), &blk.qkv_w, &blk.qkv_q);
                try ld.requantize(weights, fmtLayer(&kbuf, prefix, i, "attn.proj.weight"), &blk.proj_w, &blk.proj_q);
                try ld.requantize(weights, fmtLayer(&kbuf, prefix, i, "mlp.linear_fc1.weight"), &blk.fc1_w, &blk.fc1_q);
                try ld.requantize(weights, fmtLayer(&kbuf, prefix, i, "mlp.linear_fc2.weight"), &blk.fc2_w, &blk.fc2_q);
                // On resident loads, flush requantized tensors into slabs in bounded batches (~6 blocks) so
                // pool copies and slab copies never double the load-time memory peak.
                if (!opts.unpinned and to_own.items.len >= 72) {
                    try model_weights.ownInPlaceBatch(allocator, to_own.items);
                    to_own.clearRetainingCapacity();
                    mlx.engine.trim();
                }
            }
            try ld.requantize(weights, fmtKey(&kbuf, prefix, "merger.linear_fc1.weight"), &self.merger_fc1_w, &self.merger_fc1_q);
            try ld.requantize(weights, fmtKey(&kbuf, prefix, "merger.linear_fc2.weight"), &self.merger_fc2_w, &self.merger_fc2_q);
            if (ld.keep and ld.bf16_bytes > 0) log.info("[vision] tower kept bf16 (--vision-bf16): {d:.2} GB\n", .{@as(f64, @floatFromInt(ld.bf16_bytes)) / 1e9});
            if (ld.linears > 0) log.info("[vision] tower requantized at load: bf16 {d:.2} GB -> affine{d} {s} {d:.2} GB ({d} linears, {d} ms)\n", .{
                @as(f64, @floatFromInt(ld.bf16_bytes)) / 1e9,
                common.QUANT_BITS,
                if (ld.g64 == 0) "g128" else if (ld.g64 == ld.linears) "g64" else "g128/g64",
                @as(f64, @floatFromInt(ld.quant_bytes)) / 1e9,
                ld.linears,
                clock.read() / std.time.ns_per_ms,
            });
        }

        if (to_own.items.len > 0) {
            if (opts.unpinned) {
                try model_weights.ownInPlaceBatchUnpinned(allocator, to_own.items);
                mlx.engine.trim();
            } else {
                try model_weights.ownInPlaceBatch(allocator, to_own.items);
            }
        }
        return self;
    }

    /// Dynamic on-demand attach: opens ONLY the 1–3 shards carrying `VISION_PREFIXES` weights with `F_NOCACHE=1`,
    /// reads kept tensors into unpinned `WeightArena.allocateRegionsUnpinned()` slabs, streams requantized BF16
    /// matrices in bounded chunks inside `core.widePhase()` + `core.uncapped()` packed via
    /// `model_weights.ownInPlaceBatchUnpinned(...)` (0 `mlock` calls, 0 bytes stranded in Cooler pool), and stores
    /// `owned_weights` inside the returned `QwenVision` so `deinit()` frees both tower & weights cleanly.
    pub fn attachDynamic(io: std.Io, allocator: std.mem.Allocator, model_dir: []const u8, config: ModelConfig) !QwenVision {
        if (!mlx.engine.isEnabled()) return error.EngineNotEnabled;
        if (!config.qwen_vision) return error.MissingVisionWeights;
        const s = mlx.engine.stream();
        const quantize = !common.shared().vision_bf16;

        var cat = try catalog_mod.CheckpointCatalog.openSelected(allocator, io, model_dir, {}, isVisionKeyFilter);
        defer cat.deinit();
        const prefix = resolveCatalogPrefix(&cat) orelse return error.MissingVisionWeights;

        const KeptItem = struct {
            fd_idx: u32,
            entry: *const catalog_mod.TensorEntry,
            is_transient: bool = false,
            slot: ?model_weights.WeightArena.Slot = null,
            region: ?*model_weights.MappedRegion = null,
            host: ?[]u8 = null,
        };
        const RequantItem = struct {
            fd_idx: u32,
            entry: *const catalog_mod.TensorEntry,
            group: u32,
        };

        var open_fds: std.ArrayList(std.c.fd_t) = .empty;
        defer {
            for (open_fds.items) |fd| _ = std.c.close(fd);
            open_fds.deinit(allocator);
        }
        var kept_items: std.ArrayList(KeptItem) = .empty;
        defer {
            for (kept_items.items) |*it| {
                if (it.region) |r| model_weights.destroyRegion(r);
                if (it.host) |h| allocator.free(h);
            }
            kept_items.deinit(allocator);
        }
        var requant_items: std.ArrayList(RequantItem) = .empty;
        defer requant_items.deinit(allocator);

        for (cat.shards, 0..) |shard, si| {
            const tensors = cat.shardTensors(@intCast(si));
            var fd_idx: ?u32 = null;
            for (tensors) |*entry| {
                if (cat.get(entry.name) != entry) continue;
                if (!std.mem.startsWith(u8, entry.name, prefix)) continue;
                const entry_end = std.math.add(u64, entry.file_offset, entry.nbytes) catch return error.SafetensorsTensorOutOfBounds;
                if (entry_end > shard.file_size) return error.SafetensorsTensorOutOfBounds;
                if (fd_idx == null) {
                    const path = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ cat.dir_path, shard.name }, 0);
                    defer allocator.free(path);
                    const fd = try expert_io.openHinted(path, .{ .nocache = true, .readahead_off = false });
                    errdefer _ = std.c.close(fd);
                    const next_idx: u32 = @intCast(open_fds.items.len);
                    try open_fds.append(allocator, fd);
                    fd_idx = next_idx;
                }
                if (quantize and entry.ndim == 2) {
                    if (quantGroupAtLoad(entry.name, entry.wire_dtype == .bf16, entry.shapeSlice())) |group| {
                        try requant_items.append(allocator, .{ .fd_idx = fd_idx.?, .entry = entry, .group = group });
                        continue;
                    }
                }
                var is_transient = false;
                if (entry.ndim == 5 and std.mem.endsWith(u8, entry.name, "patch_embed.proj.weight")) {
                    var sh: [catalog_mod.MAX_DIMS]c_int = undefined;
                    if (patchProjLayout(entry.shapeCInt(&sh), config.qv_temporal_patch, config.qv_patch) == .channels_last) {
                        is_transient = true;
                    }
                }
                try kept_items.append(allocator, .{ .fd_idx = fd_idx.?, .entry = entry, .is_transient = is_transient });
            }
        }
        if (kept_items.items.len == 0) return error.MissingVisionWeights;

        std.mem.sortUnstable(KeptItem, kept_items.items, {}, struct {
            fn lt(_: void, a: KeptItem, b: KeptItem) bool {
                if (a.fd_idx != b.fd_idx) return a.fd_idx < b.fd_idx;
                if (a.entry.file_offset != b.entry.file_offset) return a.entry.file_offset < b.entry.file_offset;
                return std.mem.lessThan(u8, a.entry.name, b.entry.name);
            }
        }.lt);
        // Requantize the largest matrix (`merger.linear_fc1.weight`, ~42 MB BF16) FIRST while held memory
        // is minimal so physical peak stays strictly inside `visionAttachBytes`, then sort sequentially by (fd, offset).
        std.mem.sortUnstable(RequantItem, requant_items.items, {}, struct {
            fn lt(_: void, a: RequantItem, b: RequantItem) bool {
                const a_fc1 = std.mem.endsWith(u8, a.entry.name, "merger.linear_fc1.weight");
                const b_fc1 = std.mem.endsWith(u8, b.entry.name, "merger.linear_fc1.weight");
                if (a_fc1 != b_fc1) return a_fc1;
                if (a.fd_idx != b.fd_idx) return a.fd_idx < b.fd_idx;
                if (a.entry.file_offset != b.entry.file_offset) return a.entry.file_offset < b.entry.file_offset;
                return std.mem.lessThan(u8, a.entry.name, b.entry.name);
            }
        }.lt);

        var weights = Weights.init(allocator);
        errdefer weights.deinit();

        var io_pool = expert_io.IoPool.init(allocator, expert_io.IoPool.default_workers);
        defer io_pool.deinit();

        // 1. Load all kept (non-requantized, or all under `--vision-bf16`) tensors into unpinned WeightArena slabs.
        {
            var arena = model_weights.WeightArena.init(allocator);
            defer arena.deinit();
            for (kept_items.items) |*it| {
                const nbytes: usize = @intCast(it.entry.nbytes);
                if (nbytes == 0) {
                    it.host = try allocator.alloc(u8, 1);
                } else if (!it.is_transient and model_weights.WeightArena.packsSize(nbytes)) {
                    it.slot = try arena.reserve(nbytes);
                } else {
                    it.region = try model_weights.ownedRegionUnpinned(nbytes);
                }
            }
            try arena.allocateRegionsUnpinned();

            var reads: std.ArrayList(expert_io.ReadOp) = .empty;
            defer reads.deinit(allocator);
            try reads.ensureTotalCapacity(allocator, kept_items.items.len);
            for (kept_items.items) |*it| {
                const nbytes: usize = @intCast(it.entry.nbytes);
                if (nbytes == 0) continue;
                const dst: []u8 = if (it.slot) |slot|
                    arena.sliceBytes(slot, nbytes)
                else if (it.region) |region|
                    region.ptr[0..nbytes]
                else
                    it.host.?[0..nbytes];
                reads.appendAssumeCapacity(.{ .fd = open_fds.items[it.fd_idx], .offset = it.entry.file_offset, .dst = dst });
            }
            try io_pool.readBatch(reads.items);
            try arena.commitToEngine();

            var narrowed_to_own: std.ArrayList(mlx.mlx_array) = .empty;
            defer narrowed_to_own.deinit(allocator);

            const wide = core.widePhase();
            defer wide.end();
            const unc = core.uncapped();
            defer core.capped(unc);

            for (kept_items.items) |*it| {
                const nbytes: usize = @intCast(it.entry.nbytes);
                var shape_buf: [catalog_mod.MAX_DIMS]c_int = undefined;
                const shape = it.entry.shapeCInt(&shape_buf);
                const wrapped = if (it.slot) |slot|
                    try arena.wrapSlot(slot, nbytes, shape, it.entry.dtype)
                else if (it.region) |region| blk: {
                    it.region = null;
                    break :blk try model_weights.wrapFilledRegion(region, nbytes, shape, it.entry.dtype);
                } else blk: {
                    break :blk try model_weights.wrapSmallHostBytes(it.host.?, nbytes, shape, it.entry.dtype);
                };
                var arr = wrapped.array;
                errdefer _ = mlx.mlx_array_free(arr);
                if (model_weights.narrowsLoadedF16(it.entry.name, it.entry.ndim, it.entry.dtype)) {
                    try narrowed_to_own.ensureUnusedCapacity(allocator, 1);
                    const cast = try common.astype(arr, .bfloat16, s);
                    errdefer _ = mlx.mlx_array_free(cast);
                    try mlx.check(mlx.mlx_array_eval(cast));
                    const old = arr;
                    arr = cast;
                    _ = mlx.mlx_array_free(old);
                    narrowed_to_own.appendAssumeCapacity(arr);
                }
                const key_owned = try allocator.dupe(u8, it.entry.name);
                errdefer allocator.free(key_owned);
                try weights.map.put(key_owned, arr);
            }
            if (narrowed_to_own.items.len > 0) {
                try model_weights.ownInPlaceBatchUnpinned(allocator, narrowed_to_own.items);
                mlx.engine.trim();
            }
        }

        // 2. Stream requantized BF16 matrices in bounded chunks inside `widePhase() + uncapped()`,
        //    freeing each BF16 source immediately and packing affine-8 outputs into unpinned slabs.
        var prequant = PreQuantMap.init(allocator);
        defer {
            var it = prequant.iterator();
            while (it.next()) |e| {
                allocator.free(e.key_ptr.*);
                e.value_ptr.deinit();
            }
            prequant.deinit();
        }

        if (requant_items.items.len > 0) {
            var clock = io_util.Stopwatch.init(io);
            var total_bf16: u64 = 0;
            var total_quant: u64 = 0;
            var g64_count: u32 = 0;

            const wide = core.widePhase();
            defer wide.end();
            const unc = core.uncapped();
            defer core.capped(unc);

            var chunk_regions: std.ArrayList(?*model_weights.MappedRegion) = .empty;
            defer {
                for (chunk_regions.items) |r_opt| if (r_opt) |r| model_weights.destroyRegion(r);
                chunk_regions.deinit(allocator);
            }
            var chunk_reads: std.ArrayList(expert_io.ReadOp) = .empty;
            defer chunk_reads.deinit(allocator);
            var chunk_to_own: std.ArrayList(mlx.mlx_array) = .empty;
            defer chunk_to_own.deinit(allocator);

            var idx: usize = 0;
            while (idx < requant_items.items.len) {
                var end = idx;
                var chunk_bytes: u64 = 0;
                while (end < requant_items.items.len) {
                    const b = requant_items.items[end].entry.nbytes;
                    if (end > idx and chunk_bytes +| b > DYNAMIC_REQUANT_CHUNK_BYTES) break;
                    chunk_bytes +|= b;
                    end += 1;
                }
                const slice = requant_items.items[idx..end];
                chunk_regions.clearRetainingCapacity();
                chunk_reads.clearRetainingCapacity();
                chunk_to_own.clearRetainingCapacity();
                try chunk_regions.ensureTotalCapacity(allocator, slice.len);
                try chunk_reads.ensureTotalCapacity(allocator, slice.len);

                for (slice) |rq| {
                    const nbytes: usize = @intCast(rq.entry.nbytes);
                    const region = try model_weights.ownedRegionUnpinned(nbytes);
                    chunk_regions.appendAssumeCapacity(region);
                    chunk_reads.appendAssumeCapacity(.{
                        .fd = open_fds.items[rq.fd_idx],
                        .offset = rq.entry.file_offset,
                        .dst = region.ptr[0..nbytes],
                    });
                }
                try io_pool.readBatch(chunk_reads.items);

                for (slice, 0..) |rq, ci| {
                    const nbytes: usize = @intCast(rq.entry.nbytes);
                    var shape_buf: [catalog_mod.MAX_DIMS]c_int = undefined;
                    const shape = rq.entry.shapeCInt(&shape_buf);
                    const region = chunk_regions.items[ci].?;
                    chunk_regions.items[ci] = null;
                    const wrapped = try model_weights.wrapFilledRegion(region, nbytes, shape, rq.entry.dtype);
                    const src = wrapped.array;
                    var q = blk: {
                        defer _ = mlx.mlx_array_free(src);
                        break :blk try common.requantize(src, rq.group, s);
                    };
                    errdefer q.deinit();
                    try chunk_to_own.appendSlice(allocator, &.{ q.w, q.scales, q.biases });
                    const key_owned = try allocator.dupe(u8, rq.entry.name);
                    errdefer allocator.free(key_owned);
                    try prequant.put(key_owned, q);
                    total_bf16 += rq.entry.nbytes;
                    total_quant += common.quantizedBytes(rq.entry.shape[0], rq.entry.shape[1], rq.group);
                    if (rq.group == 64) g64_count += 1;
                }
                try model_weights.ownInPlaceBatchUnpinned(allocator, chunk_to_own.items);
                mlx.engine.trim();
                idx = end;
            }
            log.info("[vision] dynamic tower requantized: bf16 {d:.2} GB -> affine{d} {s} {d:.2} GB ({d} linears, {d} ms)\n", .{
                @as(f64, @floatFromInt(total_bf16)) / 1e9,
                common.QUANT_BITS,
                if (g64_count == 0) "g128" else if (g64_count == requant_items.items.len) "g64" else "g128/g64",
                @as(f64, @floatFromInt(total_quant)) / 1e9,
                requant_items.items.len,
                clock.read() / std.time.ns_per_ms,
            });
        }

        var self = try initFromLoaded(allocator, config, &weights, &prequant, .{
            .quantize = quantize,
            .unpinned = true,
            .allow_unseal = false,
        });
        self.owned_weights = weights;
        return self;
    }

    /// Zero-SSD-I/O, zero-GPU-byte dry phantom tower matching `config` + `--vision-bf16` for Cooler
    /// load-time `planRecord` (`p.encode`) and cold PSO warmup (`warmEngineDry`) before `core.seal(true)`.
    pub fn initDry(allocator: std.mem.Allocator, config: ModelConfig) !QwenVision {
        if (!mlx.engine.isEnabled()) return error.EngineNotEnabled;
        if (!config.qwen_vision or config.qv_depth == 0 or config.qv_hidden == 0 or config.qv_heads == 0 or
            config.qv_intermediate == 0 or config.qv_merge == 0 or config.qv_patch == 0 or
            config.qv_temporal_patch == 0 or config.qv_num_pos_emb == 0 or config.qv_out_hidden == 0)
        {
            return error.InvalidQwen4Geometry;
        }
        const s = mlx.engine.stream();
        const quantize = !common.shared().vision_bf16;
        const h: c_int = @intCast(config.qv_hidden);
        const inter: c_int = @intCast(config.qv_intermediate);
        const merge2: u32 = config.qv_merge * config.qv_merge;
        const m: c_int = @intCast(config.qv_hidden * merge2);
        const o: c_int = @intCast(config.qv_out_hidden);
        const feat: c_int = @intCast(3 * config.qv_temporal_patch * config.qv_patch * config.qv_patch);
        const num_pos: c_int = @intCast(config.qv_num_pos_emb);
        const head_dim: u32 = if (config.qv_head_dim != 0) config.qv_head_dim else config.qv_hidden / config.qv_heads;

        const blocks = try allocator.alloc(QBlock, config.qv_depth);
        for (blocks) |*blk| blk.* = .{
            .norm1_w = .{ .ctx = null },
            .norm1_b = .{ .ctx = null },
            .norm2_w = .{ .ctx = null },
            .norm2_b = .{ .ctx = null },
            .qkv_w = .{ .ctx = null },
            .qkv_b = .{ .ctx = null },
            .proj_w = .{ .ctx = null },
            .proj_b = .{ .ctx = null },
            .fc1_w = .{ .ctx = null },
            .fc1_b = .{ .ctx = null },
            .fc2_w = .{ .ctx = null },
            .fc2_b = .{ .ctx = null },
        };

        var self = QwenVision{
            .s = s,
            .own = true,
            .is_dry = true,
            .allocator = allocator,
            .depth = config.qv_depth,
            .hidden = config.qv_hidden,
            .heads = config.qv_heads,
            .head_dim = head_dim,
            .intermediate = config.qv_intermediate,
            .merge = config.qv_merge,
            .num_grid_per_side = @intFromFloat(@sqrt(@as(f64, @floatFromInt(config.qv_num_pos_emb)))),
            .out_hidden = config.qv_out_hidden,
            .patch_w = .{ .ctx = null },
            .patch_b = .{ .ctx = null },
            .pos_embed = .{ .ctx = null },
            .blocks = blocks,
            .merger_norm_w = .{ .ctx = null },
            .merger_norm_b = .{ .ctx = null },
            .merger_fc1_w = .{ .ctx = null },
            .merger_fc1_b = .{ .ctx = null },
            .merger_fc2_w = .{ .ctx = null },
            .merger_fc2_b = .{ .ctx = null },
        };
        errdefer self.deinit();

        const dryArr = struct {
            fn f(shape: []const c_int, dtype: mlx.mlx_dtype) !mlx.mlx_array {
                var a = mlx.mlx_array_new();
                errdefer if (a.ctx != null) {
                    _ = mlx.mlx_array_free(a);
                };
                try mlx.check(mlx.engine.freshArray(&a, shape, dtype));
                return a;
            }
        }.f;

        const fillDryLinear = struct {
            fn f(out_dim: c_int, in_dim: c_int, key: []const u8, do_quant: bool, w_out: *mlx.mlx_array, q_out: *?common.AffineLinear) !void {
                const dims = [2]u64{ @intCast(out_dim), @intCast(in_dim) };
                if (do_quant) if (quantGroupAtLoad(key, true, &dims)) |group| {
                    const g: c_int = @intCast(group);
                    var q = common.AffineLinear{
                        .w = .{ .ctx = null },
                        .scales = .{ .ctx = null },
                        .biases = .{ .ctx = null },
                        .bits = common.QUANT_BITS,
                        .group_size = group,
                    };
                    errdefer {
                        if (q.w.ctx != null) _ = mlx.mlx_array_free(q.w);
                        if (q.scales.ctx != null) _ = mlx.mlx_array_free(q.scales);
                        if (q.biases.ctx != null) _ = mlx.mlx_array_free(q.biases);
                    }
                    q.w = try dryArr(&.{ out_dim, @divExact(in_dim, 4) }, .uint32);
                    q.scales = try dryArr(&.{ out_dim, @divExact(in_dim, g) }, .bfloat16);
                    q.biases = try dryArr(&.{ out_dim, @divExact(in_dim, g) }, .bfloat16);
                    q_out.* = q;
                    w_out.* = .{ .ctx = null };
                    return;
                };
                w_out.* = try dryArr(&.{ out_dim, in_dim }, .bfloat16);
                q_out.* = null;
            }
        }.f;

        var rec = plan_api.Recorder.begin(allocator);
        defer rec.deinit();
        var drv: plan_api.Driver = .{ .gpa = allocator };
        defer drv.deinit();
        try core.beginRecording(.{ .dry = .{ .driver = &drv } }, &rec);
        defer core.endRecording() catch {};

        self.patch_w = try dryArr(&.{ h, feat }, .bfloat16);
        self.patch_b = try dryArr(&.{h}, .bfloat16);
        self.pos_embed = try dryArr(&.{ num_pos, h }, .bfloat16);
        self.merger_norm_w = try dryArr(&.{h}, .bfloat16);
        self.merger_norm_b = try dryArr(&.{h}, .bfloat16);
        self.merger_fc1_b = try dryArr(&.{m}, .bfloat16);
        self.merger_fc2_b = try dryArr(&.{o}, .bfloat16);
        try fillDryLinear(m, m, "vision_tower.merger.linear_fc1.weight", quantize, &self.merger_fc1_w, &self.merger_fc1_q);
        try fillDryLinear(o, m, "vision_tower.merger.linear_fc2.weight", quantize, &self.merger_fc2_w, &self.merger_fc2_q);

        for (self.blocks) |*blk| {
            blk.norm1_w = try dryArr(&.{h}, .bfloat16);
            blk.norm1_b = try dryArr(&.{h}, .bfloat16);
            blk.norm2_w = try dryArr(&.{h}, .bfloat16);
            blk.norm2_b = try dryArr(&.{h}, .bfloat16);
            blk.qkv_b = try dryArr(&.{3 * h}, .bfloat16);
            blk.proj_b = try dryArr(&.{h}, .bfloat16);
            blk.fc1_b = try dryArr(&.{inter}, .bfloat16);
            blk.fc2_b = try dryArr(&.{h}, .bfloat16);
            try fillDryLinear(3 * h, h, "vision_tower.blocks.0.attn.qkv.weight", quantize, &blk.qkv_w, &blk.qkv_q);
            try fillDryLinear(h, h, "vision_tower.blocks.0.attn.proj.weight", quantize, &blk.proj_w, &blk.proj_q);
            try fillDryLinear(inter, h, "vision_tower.blocks.0.mlp.linear_fc1.weight", quantize, &blk.fc1_w, &blk.fc1_q);
            try fillDryLinear(h, inter, "vision_tower.blocks.0.mlp.linear_fc2.weight", quantize, &blk.fc2_w, &blk.fc2_q);
        }
        return self;
    }

    fn release(self: *QwenVision) void {
        for (self.blocks) |*blk| blk.release();
        for ([_]*?common.AffineLinear{ &self.merger_fc1_q, &self.merger_fc2_q }) |q| {
            if (q.*) |*codes| codes.deinit();
            q.* = null;
        }
    }

    pub fn deinit(self: *QwenVision) void {
        self.release();
        if (self.patch_w.ctx != null) _ = mlx.mlx_array_free(self.patch_w);
        if (self.is_dry) {
            for (self.blocks) |*blk| blk.releaseDry();
            for ([_]*mlx.mlx_array{
                &self.patch_b,       &self.pos_embed,
                &self.merger_norm_w, &self.merger_norm_b,
                &self.merger_fc1_w,  &self.merger_fc1_b,
                &self.merger_fc2_w,  &self.merger_fc2_b,
            }) |a| {
                if (a.ctx != null) {
                    _ = mlx.mlx_array_free(a.*);
                    a.* = .{ .ctx = null };
                }
            }
        }
        self.allocator.free(self.blocks);
        if (!self.own) _ = mlx.mlx_stream_free(self.s);
        if (self.owned_weights) |*w| {
            w.deinit();
            self.owned_weights = null;
        }
    }

    fn bf16Scalar(self: *QwenVision, v: f32) !mlx.mlx_array {
        const f = try mlx.newFloat(v);
        defer _ = mlx.mlx_array_free(f);
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_astype(&out, f, .bfloat16, self.s));
        return out;
    }

    /// y = x · Wᵀ (+ bias). W is [out, in] (bf16 `w`, or the affine codes `q` when the load requantized it), x is [..., in].
    fn denseLinear(self: *QwenVision, x: mlx.mlx_array, w: mlx.mlx_array, b: ?mlx.mlx_array, q: ?common.AffineLinear) !mlx.mlx_array {
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        if (q) |codes| {
            try mlx.check(common.quantizedMatmul(&out, x, codes, self.s));
        } else {
            var wt = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wt);
            try mlx.check(mlx.mlx_transpose(&wt, w, self.s));
            try mlx.check(mlx.mlx_matmul(&out, x, wt, self.s));
        }
        if (b) |bv| {
            var biased = mlx.mlx_array_new();
            errdefer _ = mlx.mlx_array_free(biased);
            try mlx.check(mlx.mlx_add(&biased, out, bv, self.s));
            _ = mlx.mlx_array_free(out);
            out = biased;
        }
        return out;
    }

    fn layerNorm6(self: *QwenVision, x: mlx.mlx_array, w: mlx.mlx_array, b: mlx.mlx_array) !mlx.mlx_array {
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_fast_layer_norm(&out, x, w, b, 1e-6, self.s));
        return out;
    }

    /// nn.GELU(approx="tanh"): 0.5·x·(1+tanh(√(2/π)·(x+0.044715·x³))).
    fn geluTanh(self: *QwenVision, x: mlx.mlx_array) !mlx.mlx_array {
        const c_coeff = try self.bf16Scalar(0.7978845608028654);
        defer _ = mlx.mlx_array_free(c_coeff);
        const c_inner = try self.bf16Scalar(0.044715);
        defer _ = mlx.mlx_array_free(c_inner);
        const c_three = try self.bf16Scalar(3.0);
        defer _ = mlx.mlx_array_free(c_three);
        const c_one = try self.bf16Scalar(1.0);
        defer _ = mlx.mlx_array_free(c_one);
        const c_half = try self.bf16Scalar(0.5);
        defer _ = mlx.mlx_array_free(c_half);

        var x3 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x3);
        try mlx.check(mlx.mlx_power(&x3, x, c_three, self.s));
        var inner = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(inner);
        try mlx.check(mlx.mlx_multiply(&inner, c_inner, x3, self.s));
        var sum = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sum);
        try mlx.check(mlx.mlx_add(&sum, x, inner, self.s));
        var scaled = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(scaled);
        try mlx.check(mlx.mlx_multiply(&scaled, c_coeff, sum, self.s));
        var th = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(th);
        try mlx.check(mlx.mlx_tanh(&th, scaled, self.s));
        var onep = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(onep);
        try mlx.check(mlx.mlx_add(&onep, c_one, th, self.s));
        var xt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xt);
        try mlx.check(mlx.mlx_multiply(&xt, x, onep, self.s));
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_multiply(&out, xt, c_half, self.s));
        return out;
    }

    /// nn.GELU() exact: 0.5·x·(1+erf(x/√2)). Used by the PatchMerger.
    fn geluExact(self: *QwenVision, x: mlx.mlx_array) !mlx.mlx_array {
        const inv_sqrt2 = try self.bf16Scalar(0.7071067811865476);
        defer _ = mlx.mlx_array_free(inv_sqrt2);
        const c_one = try self.bf16Scalar(1.0);
        defer _ = mlx.mlx_array_free(c_one);
        const c_half = try self.bf16Scalar(0.5);
        defer _ = mlx.mlx_array_free(c_half);
        var t = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(t);
        try mlx.check(mlx.mlx_multiply(&t, x, inv_sqrt2, self.s));
        var e = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(e);
        try mlx.check(mlx.mlx_erf(&e, t, self.s));
        var onep = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(onep);
        try mlx.check(mlx.mlx_add(&onep, c_one, e, self.s));
        var xt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xt);
        try mlx.check(mlx.mlx_multiply(&xt, x, onep, self.s));
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_multiply(&out, xt, c_half, self.s));
        return out;
    }

    /// rotate_half over the last dim (split at dim/2): concat(-x2, x1).
    fn rotateHalf(self: *QwenVision, x: mlx.mlx_array, n: c_int, hd: c_int) !mlx.mlx_array {
        const half = @divExact(hd, 2);
        const strides = [_]c_int{ 1, 1, 1 };
        const start1 = [_]c_int{ 0, 0, half };
        const stop1 = [_]c_int{ n, self.headsC(), hd };
        var x2 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x2);
        try mlx.check(mlx.mlx_slice(&x2, x, &start1, 3, &stop1, 3, &strides, 3, self.s));
        const start0 = [_]c_int{ 0, 0, 0 };
        const stop0 = [_]c_int{ n, self.headsC(), half };
        var x1 = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(x1);
        try mlx.check(mlx.mlx_slice(&x1, x, &start0, 3, &stop0, 3, &strides, 3, self.s));
        var neg = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(neg);
        try mlx.check(mlx.mlx_negative(&neg, x2, self.s));
        const arrs = [_]mlx.mlx_array{ neg, x1 };
        const vec = mlx.mlx_vector_array_new_data(&arrs, 2);
        defer _ = mlx.mlx_vector_array_free(vec);
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_concatenate_axis(&out, vec, -1, self.s));
        return out;
    }

    inline fn headsC(self: *QwenVision) c_int {
        return @intCast(self.heads);
    }

    /// Apply vision 2D RoPE: out = x·cos + rotate_half(x)·sin. x is [N, heads, hd],
    /// cos/sin are [N, 1, hd] (broadcast over heads).
    fn applyVisionRope(self: *QwenVision, x: mlx.mlx_array, cos: mlx.mlx_array, sin: mlx.mlx_array, n: c_int, hd: c_int) !mlx.mlx_array {
        var xcos = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(xcos);
        try mlx.check(mlx.mlx_multiply(&xcos, x, cos, self.s));
        const rh = try self.rotateHalf(x, n, hd);
        defer _ = mlx.mlx_array_free(rh);
        var rsin = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(rsin);
        try mlx.check(mlx.mlx_multiply(&rsin, rh, sin, self.s));
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_add(&out, xcos, rsin, self.s));
        return out;
    }

    /// Build per-token vision-RoPE cos/sin tables [N, 1, head_dim] (bf16) for a
    /// single image, in merge-block token order. VisionRotaryEmbedding(head_dim/2):
    /// 16 freqs; each token gets [h_emb(16) ‖ w_emb(16)], tiled ×2 over head_dim.
    fn buildVisionRope(self: *QwenVision, grid_h: u32, grid_w: u32) !struct { cos: mlx.mlx_array, sin: mlx.mlx_array } {
        const hd: usize = self.head_dim;
        const n: usize = @as(usize, grid_h) * grid_w;
        const cos_buf = try self.allocator.alloc(f32, n * hd);
        defer self.allocator.free(cos_buf);
        const sin_buf = try self.allocator.alloc(f32, n * hd);
        defer self.allocator.free(sin_buf);
        try fillVisionRopeHost(self.allocator, grid_h, grid_w, hd, self.merge, self.rope_theta, cos_buf, sin_buf);

        const shape = [_]c_int{ @intCast(n), 1, @intCast(hd) };
        const cos_f = try mlx.newData(cos_buf.ptr, &shape, .float32);
        defer _ = mlx.mlx_array_free(cos_f);
        const sin_f = try mlx.newData(sin_buf.ptr, &shape, .float32);
        defer _ = mlx.mlx_array_free(sin_f);
        var cos = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(cos);
        try mlx.check(mlx.mlx_astype(&cos, cos_f, .bfloat16, self.s));
        var sin = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(sin);
        try mlx.check(mlx.mlx_astype(&sin, sin_f, .bfloat16, self.s));
        return .{ .cos = cos, .sin = sin };
    }

    fn fillVisionRopeHost(
        allocator: std.mem.Allocator,
        grid_h: u32,
        grid_w: u32,
        hd: usize,
        merge: u32,
        rope_theta: f64,
        cos_buf: []f32,
        sin_buf: []f32,
    ) !void {
        const half = hd / 2;
        const nfreq = half / 2;
        if (grid_h == 0 or grid_w == 0 or nfreq == 0) return;
        const mh = grid_h / merge;
        const mw = grid_w / merge;

        const inv_freq = try allocator.alloc(f64, nfreq);
        defer allocator.free(inv_freq);
        for (0..nfreq) |k| {
            const exp = -@as(f64, @floatFromInt(2 * k)) / @as(f64, @floatFromInt(half));
            inv_freq[k] = std.math.pow(f64, rope_theta, exp);
        }

        const row_cos = try allocator.alloc(f32, @as(usize, grid_h) * nfreq);
        defer allocator.free(row_cos);
        const row_sin = try allocator.alloc(f32, @as(usize, grid_h) * nfreq);
        defer allocator.free(row_sin);
        const col_cos = try allocator.alloc(f32, @as(usize, grid_w) * nfreq);
        defer allocator.free(col_cos);
        const col_sin = try allocator.alloc(f32, @as(usize, grid_w) * nfreq);
        defer allocator.free(col_sin);

        for (0..grid_h) |r| {
            const rf: f64 = @floatFromInt(r);
            for (0..nfreq) |k| {
                const ah = rf * inv_freq[k];
                row_cos[r * nfreq + k] = @floatCast(@cos(ah));
                row_sin[r * nfreq + k] = @floatCast(@sin(ah));
            }
        }
        for (0..grid_w) |c| {
            const cf: f64 = @floatFromInt(c);
            for (0..nfreq) |k| {
                const aw = cf * inv_freq[k];
                col_cos[c * nfreq + k] = @floatCast(@cos(aw));
                col_sin[c * nfreq + k] = @floatCast(@sin(aw));
            }
        }

        const V8 = @Vector(8, f32);
        var token: usize = 0;
        var bh: usize = 0;
        while (bh < mh) : (bh += 1) {
            var bw: usize = 0;
            while (bw < mw) : (bw += 1) {
                var ir: usize = 0;
                while (ir < merge) : (ir += 1) {
                    const row = bh * merge + ir;
                    const rc = row_cos[row * nfreq ..][0..nfreq];
                    const rs = row_sin[row * nfreq ..][0..nfreq];
                    var ic: usize = 0;
                    while (ic < merge) : (ic += 1) {
                        const col = bw * merge + ic;
                        const cc = col_cos[col * nfreq ..][0..nfreq];
                        const cs = col_sin[col * nfreq ..][0..nfreq];
                        const o = token * hd;
                        var k: usize = 0;
                        while (k + 8 <= nfreq) : (k += 8) {
                            const vrc: V8 = rc[k..][0..8].*;
                            const vrs: V8 = rs[k..][0..8].*;
                            const vcc: V8 = cc[k..][0..8].*;
                            const vcs: V8 = cs[k..][0..8].*;
                            cos_buf[o + k ..][0..8].* = vrc;
                            cos_buf[o + nfreq + k ..][0..8].* = vcc;
                            cos_buf[o + half + k ..][0..8].* = vrc;
                            cos_buf[o + half + nfreq + k ..][0..8].* = vcc;
                            sin_buf[o + k ..][0..8].* = vrs;
                            sin_buf[o + nfreq + k ..][0..8].* = vcs;
                            sin_buf[o + half + k ..][0..8].* = vrs;
                            sin_buf[o + half + nfreq + k ..][0..8].* = vcs;
                        }
                        while (k < nfreq) : (k += 1) {
                            cos_buf[o + k] = rc[k];
                            cos_buf[o + nfreq + k] = cc[k];
                            cos_buf[o + half + k] = rc[k];
                            cos_buf[o + half + nfreq + k] = cc[k];
                            sin_buf[o + k] = rs[k];
                            sin_buf[o + nfreq + k] = cs[k];
                            sin_buf[o + half + k] = rs[k];
                            sin_buf[o + half + nfreq + k] = cs[k];
                        }
                        token += 1;
                    }
                }
            }
        }
    }

    /// Interpolated learned position embeddings, merge-block order → [N, hidden] bf16.
    fn posEmbedInterpolate(self: *QwenVision, grid_h: u32, grid_w: u32) !mlx.mlx_array {
        const G = self.num_grid_per_side;
        const merge = self.merge;
        const mh = grid_h / merge;
        const mw = grid_w / merge;
        const n: usize = grid_h * grid_w;

        // Per-axis bilinear endpoints from linspace(0, G-1, grid).
        const Axis = struct { floor: []i32, ceil: []i32, frac: []f64 };
        const mkAxis = struct {
            fn f(a: std.mem.Allocator, len: u32, gside: u32) !Axis {
                const fl = try a.alloc(i32, len);
                const cl = try a.alloc(i32, len);
                const fr = try a.alloc(f64, len);
                const last: f64 = @floatFromInt(gside - 1);
                for (0..len) |i| {
                    const v: f64 = if (len == 1) 0.0 else last * @as(f64, @floatFromInt(i)) / @as(f64, @floatFromInt(len - 1));
                    const flo: i32 = @intFromFloat(v); // truncation toward 0 == floor for v>=0
                    fl[i] = flo;
                    cl[i] = @min(flo + 1, @as(i32, @intCast(gside - 1)));
                    fr[i] = v - @as(f64, @floatFromInt(flo));
                }
                return .{ .floor = fl, .ceil = cl, .frac = fr };
            }
        }.f;

        // The host scratch of one call, freed whole on every path.
        var scratch = std.heap.ArenaAllocator.init(self.allocator);
        defer scratch.deinit();
        const sa = scratch.allocator();
        const ha = try mkAxis(sa, grid_h, G);
        const wa = try mkAxis(sa, grid_w, G);

        // Four corner index arrays + weights, emitted directly in merge-block order.
        var idx: [4][]i32 = undefined;
        var wgt: [4][]f32 = undefined;
        inline for (0..4) |c| {
            idx[c] = try sa.alloc(i32, n);
            wgt[c] = try sa.alloc(f32, n);
        }

        var token: usize = 0;
        var bh: usize = 0;
        while (bh < mh) : (bh += 1) {
            var bw: usize = 0;
            while (bw < mw) : (bw += 1) {
                var ir: usize = 0;
                while (ir < merge) : (ir += 1) {
                    var ic: usize = 0;
                    while (ic < merge) : (ic += 1) {
                        const row = bh * merge + ir;
                        const col = bw * merge + ic;
                        const hf = ha.floor[row];
                        const hc = ha.ceil[row];
                        const wf = wa.floor[col];
                        const wc = wa.ceil[col];
                        const dh = ha.frac[row];
                        const dw = wa.frac[col];
                        const gi: i32 = @intCast(G);
                        idx[0][token] = hf * gi + wf;
                        idx[1][token] = hf * gi + wc;
                        idx[2][token] = hc * gi + wf;
                        idx[3][token] = hc * gi + wc;
                        wgt[0][token] = @floatCast((1.0 - dh) * (1.0 - dw));
                        wgt[1][token] = @floatCast((1.0 - dh) * dw);
                        wgt[2][token] = @floatCast(dh * (1.0 - dw));
                        wgt[3][token] = @floatCast(dh * dw);
                        token += 1;
                    }
                }
            }
        }

        const idx_shape = [_]c_int{@intCast(n)};
        const wshape = [_]c_int{ @intCast(n), 1 };
        var acc = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(acc);
        var first = true;
        inline for (0..4) |c| {
            const ix = try mlx.newData(idx[c].ptr, &idx_shape, .int32);
            defer _ = mlx.mlx_array_free(ix);
            var gathered = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(gathered);
            try mlx.check(mlx.mlx_take_axis(&gathered, self.pos_embed, ix, 0, self.s)); // [N, hidden]
            const wf = try mlx.newData(wgt[c].ptr, &wshape, .float32);
            defer _ = mlx.mlx_array_free(wf);
            var wbf = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(wbf);
            try mlx.check(mlx.mlx_astype(&wbf, wf, .bfloat16, self.s));
            var weighted = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(weighted);
            try mlx.check(mlx.mlx_multiply(&weighted, gathered, wbf, self.s));
            if (first) {
                // astype-copy so `acc` owns an array independent of `weighted`'s defer.
                try mlx.check(mlx.mlx_astype(&acc, weighted, .bfloat16, self.s));
                first = false;
            } else {
                var sum = mlx.mlx_array_new();
                errdefer _ = mlx.mlx_array_free(sum);
                try mlx.check(mlx.mlx_add(&sum, acc, weighted, self.s));
                _ = mlx.mlx_array_free(acc);
                acc = sum;
            }
        }
        return acc;
    }

    fn dropSheet(self: *QwenVision, sheet: *mlx.mlx_array) !void {
        _ = mlx.mlx_array_free(sheet.*);
        sheet.* = .{ .ctx = null };
        if (self.own) try mlx.engine.submit();
    }

    /// Self-attention over all patches (single image → full bidirectional).
    fn attention(self: *QwenVision, normed: mlx.mlx_array, blk: QBlock, cos: mlx.mlx_array, sin: mlx.mlx_array, n: c_int) !mlx.mlx_array {
        const hd: c_int = @intCast(self.head_dim);
        const heads: c_int = self.headsC();
        const qkv = try self.denseLinear(normed, blk.qkv_w, blk.qkv_b, blk.qkv_q); // [N, 3*hidden]
        defer _ = mlx.mlx_array_free(qkv);
        // [N, 3, heads, hd]
        var r = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(r);
        const rshape = [_]c_int{ n, 3, heads, hd };
        try mlx.check(mlx.mlx_reshape(&r, qkv, &rshape, 4, self.s));

        const sl_strides = [_]c_int{ 1, 1, 1, 1 };
        var parts: [3]mlx.mlx_array = undefined;
        var made: usize = 0;
        defer for (parts[0..made]) |p| {
            _ = mlx.mlx_array_free(p);
        };
        inline for (0..3) |j| {
            const start = [_]c_int{ 0, @intCast(j), 0, 0 };
            const stop = [_]c_int{ n, @intCast(j + 1), heads, hd };
            var sliced = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sliced);
            try mlx.check(mlx.mlx_slice(&sliced, r, &start, 4, &stop, 4, &sl_strides, 4, self.s));
            const flat = [_]c_int{ n, heads, hd };
            parts[j] = mlx.mlx_array_new(); // [N, heads, hd]
            made += 1;
            try mlx.check(mlx.mlx_reshape(&parts[j], sliced, &flat, 3, self.s));
        }

        const q_rope = try self.applyVisionRope(parts[0], cos, sin, n, hd);
        defer _ = mlx.mlx_array_free(q_rope);
        const k_rope = try self.applyVisionRope(parts[1], cos, sin, n, hd);
        defer _ = mlx.mlx_array_free(k_rope);

        // [N, heads, hd] → [heads, N, hd], in fp32 to mirror the reference's
        // fused SDPA (bf16 in/out, fp32 internal accumulation). Computing the
        // score/softmax/context core in bf16 leaves sparse ~0.9 outliers on
        // high-variance channels; fp32 internals match the reference far closer.
        const perm = [_]c_int{ 1, 0, 2 };
        var qh = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(qh);
        try mlx.check(mlx.mlx_transpose_axes(&qh, q_rope, &perm, 3, self.s));
        try mlx.check(mlx.mlx_astype(&qh, qh, .float32, self.s));
        var kh = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(kh);
        try mlx.check(mlx.mlx_transpose_axes(&kh, k_rope, &perm, 3, self.s));
        try mlx.check(mlx.mlx_astype(&kh, kh, .float32, self.s));
        var vh = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(vh);
        try mlx.check(mlx.mlx_transpose_axes(&vh, parts[2], &perm, 3, self.s));
        try mlx.check(mlx.mlx_astype(&vh, vh, .float32, self.s));

        const kperm = [_]c_int{ 0, 2, 1 };
        var kt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(kt);
        try mlx.check(mlx.mlx_transpose_axes(&kt, kh, &kperm, 3, self.s));
        const scale = try mlx.newFloat(1.0 / @sqrt(@as(f32, @floatFromInt(self.head_dim))));
        defer _ = mlx.mlx_array_free(scale);

        // A row's scores, softmax and context are the whole sheet's: the reductions run along keys, never queries.
        const rows: c_int = @intCast(@min(self.attn_rows, @as(u32, @intCast(n))));
        const chunks: usize = @intCast(@divFloor(n + rows - 1, rows));
        const outs = try self.allocator.alloc(mlx.mlx_array, chunks);
        defer self.allocator.free(outs);
        var done: usize = 0;
        defer for (outs[0..done]) |o| {
            _ = mlx.mlx_array_free(o);
        };
        const ones = [_]c_int{ 1, 1, 1 };
        for (outs, 0..) |*out, c| {
            const r0: c_int = @as(c_int, @intCast(c)) * rows;
            var qc = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(qc);
            try mlx.check(mlx.mlx_slice(&qc, qh, &[_]c_int{ 0, r0, 0 }, 3, &[_]c_int{ heads, @min(n, r0 + rows), hd }, 3, &ones, 3, self.s));
            // Each [heads, rows, N] f32 sheet goes as soon as the next is made. The engine reuses a buffer only once
            // the pass that freed it is handed over, so each drop hands it over: two sheets at a time, not three.
            var sheets: [3]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new() };
            defer for (sheets) |sh| {
                if (sh.ctx != null) _ = mlx.mlx_array_free(sh);
            };
            try mlx.check(mlx.mlx_matmul(&sheets[0], qc, kt, self.s)); // scores
            try mlx.check(mlx.mlx_multiply(&sheets[1], sheets[0], scale, self.s)); // scaled
            try self.dropSheet(&sheets[0]);
            try mlx.check(mlx.mlx_softmax_axis(&sheets[2], sheets[1], -1, true, self.s)); // probs
            try self.dropSheet(&sheets[1]);
            var ctx32 = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ctx32);
            try mlx.check(mlx.mlx_matmul(&ctx32, sheets[2], vh, self.s)); // [heads, rows, hd] f32
            try self.dropSheet(&sheets[2]);
            var ctx = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(ctx);
            try mlx.check(mlx.mlx_astype(&ctx, ctx32, .bfloat16, self.s));
            out.* = mlx.mlx_array_new(); // [rows, heads, hd]
            done += 1;
            try mlx.check(mlx.mlx_transpose_axes(out, ctx, &perm, 3, self.s));
        }
        const vec = mlx.mlx_vector_array_new_data(outs.ptr, outs.len);
        defer _ = mlx.mlx_vector_array_free(vec);
        var joined = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(joined);
        try mlx.check(mlx.mlx_concatenate_axis(&joined, vec, 0, self.s));
        var flat = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(flat);
        const fshape = [_]c_int{ n, @intCast(self.hidden) };
        try mlx.check(mlx.mlx_reshape(&flat, joined, &fshape, 2, self.s));
        return self.denseLinear(flat, blk.proj_w, blk.proj_b, blk.proj_q);
    }

    /// Patch counts whose blocks (N rows) and merger (N/4) reach every plan the engine picks for the tower's products:
    /// the vector kernels, split-K and whole tiles, N aligned and not; and a two-group video for the join.
    const warm_patches = [_]u32{ 4, 16, 60, 64, 256, 1020, 1024 };
    /// Patches from which a block's attention takes kernels no grid of `warm_patches` reaches: the looped softmax (past
    /// 4,096 keys) and the context product's other K step (`matmul.fusedNaxTile`). The warm makes them by shape alone.
    const context_patches: u32 = 8192;
    /// Warms that ran in this process: a test reads it to see that a load from a manifest ran none.
    pub var warms: u32 = 0;

    fn warmKey(self: *const QwenVision, buf: *[96]u8) ![]const u8 {
        return std.fmt.bufPrint(buf, "{s}/{d}.{d}.{d}.{d}.{d}/w3", .{
            if (self.blocks[0].qkv_q != null) "q8" else "bf16",
            self.hidden,
            self.heads,
            self.intermediate,
            self.merge,
            self.out_hidden,
        });
    }

    /// Pre-compiles dynamic-attach helper PSOs (`mlx_quantize` for both `g=128` and `g=64`, 5D `patch_embed`
    /// transpose+reshape, and 1D F16->BF16 cast) dry before `core.seal(true)` so first-image attach hits 0 late PSOs.
    fn warmAttachOpsDry(self: *QwenVision, stage: *probe_driver.DryStage) !void {
        const Body = struct {
            tower: *QwenVision,
            fn run(ctx: @This()) !void {
                const s = ctx.tower.s;
                const scope = mlx.engine.enter(s);
                defer scope.end();

                var dummy = mlx.mlx_array_new();
                defer if (dummy.ctx != null) {
                    _ = mlx.mlx_array_free(dummy);
                };
                try mlx.check(mlx.engine.freshArray(&dummy, &[_]c_int{ 128, 128 }, .bfloat16));
                for ([_]u32{ 128, 64 }) |group| {
                    var q = try common.requantize(dummy, group, s);
                    q.deinit();
                }

                // 5D `channels_last` patch_embed transpose `{0, 4, 1, 2, 3}` + reshape.
                var conv = mlx.mlx_array_new();
                defer if (conv.ctx != null) {
                    _ = mlx.mlx_array_free(conv);
                };
                try mlx.check(mlx.engine.freshArray(&conv, &[_]c_int{ 2, 2, 2, 2, 3 }, .bfloat16));
                const perm = [_]c_int{ 0, 4, 1, 2, 3 };
                var transposed = mlx.mlx_array_new();
                defer if (transposed.ctx != null) {
                    _ = mlx.mlx_array_free(transposed);
                };
                try mlx.check(mlx.mlx_transpose_axes(&transposed, conv, &perm, 5, s));
                var flat = mlx.mlx_array_new();
                defer if (flat.ctx != null) {
                    _ = mlx.mlx_array_free(flat);
                };
                try mlx.check(mlx.mlx_reshape(&flat, transposed, &[_]c_int{ 2, 24 }, 2, s));
                try mlx.check(mlx.mlx_array_eval(flat));

                // 1D F16 -> BF16 cast parity with `model_weights.narrowsLoadedF16`.
                var f16_1d = mlx.mlx_array_new();
                defer if (f16_1d.ctx != null) {
                    _ = mlx.mlx_array_free(f16_1d);
                };
                try mlx.check(mlx.engine.freshArray(&f16_1d, &[_]c_int{16}, .float16));
                const bf16_1d = try common.astype(f16_1d, .bfloat16, s);
                defer _ = mlx.mlx_array_free(bf16_1d);
                try mlx.check(mlx.mlx_array_eval(bf16_1d));
            }
        };
        _ = try stage.run(Body{ .tower = self }, Body.run);
    }

    /// Cold-boot dry PSO warmup for a dry phantom tower (`initDry`): compiles all ViT image/video/context
    /// pipelines plus `mlx_quantize(g=128|64)` and 5D `patch_embed` transpose before `core.seal(true)` with
    /// zero GPU weight bytes and zero SSD I/O. Skips in 0 ms when the manifest or process already warmed `key`.
    pub fn warmEngineDry(self: *QwenVision) !void {
        if (!self.own or self.blocks.len == 0) return;
        var key_buf: [96]u8 = undefined;
        const key = self.warmKey(&key_buf) catch return error.TensorShape;
        const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
        if (cooler_pipelines.takeVisionWarmMarker(key)) return;
        warms += 1;
        const making = @import("../arch/handle.zig").making(true).?;
        defer making.end();
        var clock = io_util.Stopwatch.init(std.Io.Threaded.global_single_threaded.io());
        const made_before = mlx.engine.pipelinesMade().count;
        const feat: usize = @intCast(mlx.getShape(self.patch_w)[1]);
        const all = self.blocks;
        self.blocks = all[0..1];
        defer self.blocks = all;

        core.holdDryStorePool();
        defer core.releaseDryStorePool();
        var stage = probe_driver.DryStage.init(self.allocator);
        defer stage.deinit();

        const PatchBody = struct {
            tower: *QwenVision,
            n: u32,
            feat: usize,
            video: bool,
            fn run(ctx: @This()) !void {
                const scope = mlx.engine.enter(ctx.tower.s);
                defer scope.end();
                var patches = mlx.mlx_array_new();
                defer if (patches.ctx != null) {
                    _ = mlx.mlx_array_free(patches);
                };
                try mlx.check(mlx.engine.freshArray(&patches, &[_]c_int{ @intCast(ctx.n), @intCast(ctx.feat) }, .float32));
                const out = if (ctx.video)
                    try ctx.tower.forwardVideo(patches, 2, ctx.tower.merge, ctx.tower.merge)
                else
                    try ctx.tower.forward(patches, ctx.n / ctx.tower.merge, ctx.tower.merge);
                _ = mlx.mlx_array_free(out);
            }
        };
        for (warm_patches ++ [_]u32{0}) |n_or_video| {
            const video = n_or_video == 0;
            const n: u32 = if (video) 2 * self.merge * self.merge else n_or_video;
            _ = try stage.run(PatchBody{ .tower = self, .n = n, .feat = feat, .video = video }, PatchBody.run);
        }

        const ContextBody = struct {
            tower: *QwenVision,
            keys: u32,
            fn run(ctx: @This()) !void {
                const s = ctx.tower.s;
                const scope = mlx.engine.enter(s);
                defer scope.end();
                var scores = mlx.mlx_array_new();
                defer if (scores.ctx != null) {
                    _ = mlx.mlx_array_free(scores);
                };
                try mlx.check(mlx.engine.freshArray(&scores, &[_]c_int{ @intCast(ctx.tower.heads), 4, @intCast(ctx.keys) }, .float32));
                var vh = mlx.mlx_array_new();
                defer if (vh.ctx != null) {
                    _ = mlx.mlx_array_free(vh);
                };
                try mlx.check(mlx.engine.freshArray(&vh, &[_]c_int{ @intCast(ctx.tower.heads), @intCast(ctx.keys), @intCast(ctx.tower.head_dim) }, .float32));
                var probs = mlx.mlx_array_new();
                defer if (probs.ctx != null) {
                    _ = mlx.mlx_array_free(probs);
                };
                try mlx.check(mlx.mlx_softmax_axis(&probs, scores, -1, true, s));
                var out = mlx.mlx_array_new();
                defer if (out.ctx != null) {
                    _ = mlx.mlx_array_free(out);
                };
                try mlx.check(mlx.mlx_matmul(&out, probs, vh, s));
                try mlx.check(mlx.mlx_array_eval(out));
            }
        };
        _ = try stage.run(ContextBody{ .tower = self, .keys = context_patches }, ContextBody.run);
        try self.warmAttachOpsDry(&stage);
        log.info("[vision] engine tower dry-warmed: {d} pipelines, {d} ms\n", .{ mlx.engine.pipelinesMade().count - made_before, clock.read() / std.time.ns_per_ms });
        cooler_pipelines.recordVisionWarmMarker(key);
    }

    /// A Cooler load's tower, before the load seals: one block at each of `warm_patches`, so an image compiles nothing
    /// inside a request. A manifest of the tower's key that holds the warm makes its pipelines instead.
    pub fn warmEngine(self: *QwenVision) !void {
        if (!self.own or self.blocks.len == 0) return;
        var key_buf: [96]u8 = undefined;
        const key = self.warmKey(&key_buf) catch return error.TensorShape;
        const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
        if (cooler_pipelines.takeVisionWarmMarker(key)) return;
        warms += 1;
        const making = @import("../arch/handle.zig").making(true).?;
        defer making.end();
        var clock = io_util.Stopwatch.init(std.Io.Threaded.global_single_threaded.io());
        const made_before = mlx.engine.pipelinesMade().count;
        const feat: usize = @intCast(mlx.getShape(self.patch_w)[1]);
        const all = self.blocks;
        self.blocks = all[0..1];
        defer self.blocks = all;
        for (warm_patches ++ [_]u32{0}) |n_or_video| {
            const video = n_or_video == 0;
            const n: u32 = if (video) 2 * self.merge * self.merge else n_or_video;
            const zeros = try self.allocator.alloc(f32, n * feat);
            defer self.allocator.free(zeros);
            @memset(zeros, 0);
            // The engine's own array, made between forwards: the pool's cap rises by it until the encode's replaces it.
            mlx.engine.room(&.{zeros.len * @sizeOf(f32)});
            const patches = blk: {
                const scope = mlx.engine.enter(self.s);
                defer scope.end();
                break :blk try mlx.newData(zeros.ptr, &[_]c_int{ @intCast(n), @intCast(feat) }, .float32);
            };
            defer _ = mlx.mlx_array_free(patches);
            const out = if (video) try self.forwardVideo(patches, 2, self.merge, self.merge) else try self.forward(patches, n / self.merge, self.merge);
            _ = mlx.mlx_array_free(out);
        }
        try self.warmContext(context_patches);
        var stage = probe_driver.DryStage.init(self.allocator);
        defer stage.deinit();
        try self.warmAttachOpsDry(&stage);
        mlx.engine.trim();
        log.info("[vision] engine tower warmed: {d} pipelines, {d} ms\n", .{ mlx.engine.pipelinesMade().count - made_before, clock.read() / std.time.ns_per_ms });
        cooler_pipelines.recordVisionWarmMarker(key);
    }

    /// A few query rows' softmax and context product over `keys` patches, on operands laid out as `attention` makes
    /// them on the engine (fresh f32 sheets and values, a batch per head): the kernels a block over that many keys
    /// takes, made without its image. Each product makes every row count's kernels before the seal.
    fn warmContext(self: *QwenVision, keys: u32) !void {
        const heads: usize = self.heads;
        const rows: usize = 4;
        const sheet = heads * rows * keys;
        const values = heads * keys * self.head_dim;
        const zeros = try self.allocator.alloc(f32, @max(sheet, values));
        defer self.allocator.free(zeros);
        @memset(zeros, 0);
        mlx.engine.room(&.{ 4 * sheet, 4 * values, 4 * sheet, 4 * heads * rows * self.head_dim });
        const scope = mlx.engine.enter(self.s);
        defer scope.end();
        const scores = try mlx.newData(zeros.ptr, &[_]c_int{ @intCast(heads), @intCast(rows), @intCast(keys) }, .float32);
        defer _ = mlx.mlx_array_free(scores);
        const vh = try mlx.newData(zeros.ptr, &[_]c_int{ @intCast(heads), @intCast(keys), @intCast(self.head_dim) }, .float32);
        defer _ = mlx.mlx_array_free(vh);
        var probs = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(probs);
        try mlx.check(mlx.mlx_softmax_axis(&probs, scores, -1, true, self.s));
        var ctx = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(ctx);
        try mlx.check(mlx.mlx_matmul(&ctx, probs, vh, self.s));
        try mlx.check(mlx.mlx_array_eval(ctx));
    }

    /// Encode one image. `patches` = pixel_values [N, C*tps*ps*ps] (merge order).
    /// The engine's stream when the tower runs there: where its caller makes patch arrays and joins spans.
    pub fn ownStream(self: *const QwenVision) ?mlx.mlx_stream {
        return if (self.own) self.s else null;
    }

    pub fn writesMedia(self: *const QwenVision) bool {
        return self.own;
    }

    pub fn makeMedia(self: *const QwenVision, rows: usize) !mlx.mlx_array {
        return @import("../tensor/plan/plan_host.zig").encode_media.makeMedia(self.out_hidden, rows, .bfloat16);
    }

    pub fn encodeIntoRaw(self: *QwenVision, media: *mlx.mlx_array, row0: usize, pixels: []const u8, grid_h: u32, grid_w: u32) !void {
        const encode_media = @import("../tensor/plan/plan_host.zig").encode_media;
        const s = mlx.engine.stream();
        const scope = mlx.engine.enter(s);
        defer scope.end();
        const n: usize = @as(usize, grid_h) * grid_w;
        const feat: usize = @intCast(mlx.getShape(self.patch_w)[1]);
        if (pixels.len != n * feat * @sizeOf(f32)) return error.InvalidPatchGrid;
        const patches = try mlx.newData(pixels.ptr, &[_]c_int{ @intCast(n), @intCast(feat) }, .float32);
        defer _ = mlx.mlx_array_free(patches);
        const sp = try self.forward(patches, grid_h, grid_w);
        defer _ = mlx.mlx_array_free(sp);
        try encode_media.writeRows(media, row0, sp, self.out_hidden, s);
    }

    pub fn encodeInto(self: *QwenVision, xfm: *@import("../trunk.zig").Trunk, media: *mlx.mlx_array, row0: usize, pixels: []const u8, grid_h: u32, grid_w: u32) !void {
        const encode_media = @import("../tensor/plan/plan_host.zig").encode_media;
        const plans = @import("qwen4_state.zig").ofConst(xfm).plans;
        return encode_media.runInto(*QwenVision, if (plans) |p| &p.host else null, "[qwen4-plan]", self, media, row0, pixels, grid_h, grid_w, encodeIntoRaw);
    }

    pub fn forward(self: *QwenVision, patches: mlx.mlx_array, grid_h: u32, grid_w: u32) !mlx.mlx_array {
        return self.forwardWithBilling(patches, grid_h, grid_w, .self_billed);
    }

    pub fn forwardWithBilling(self: *QwenVision, patches: mlx.mlx_array, grid_h: u32, grid_w: u32, billing: BillingMode) !mlx.mlx_array {
        // On the engine its ops take over the pass, and an MLX stream among them is refused by name.
        const run: ?mlx.engine.Makers = if (self.own) mlx.engine.makers(true) else null;
        defer if (run) |made| made.end();
        const n: c_int = @intCast(grid_h * grid_w);
        // On the engine the encode runs inside its bill: an over-run is a named refusal, never a Metal OOM. A caller
        // that manages its own whole-encode pool bill passes `.caller_billed`, and planned encodes run on the static arena.
        const planned = @import("../tensor/plan/plan_api.zig").current().mode != .off;
        const capped = billing.capsPool(self.own, planned);
        if (capped) try mlx.engine.budget(scratchOf(.{ .heads = self.heads, .head_dim = self.head_dim, .hidden = self.hidden, .intermediate = self.intermediate }, self.attn_rows, @intCast(n)));
        defer if (capped) mlx.engine.budget(std.math.maxInt(u64)) catch {};
        // The residual: replaced in place, and freed on any failure.
        var x = mlx.mlx_array_new();
        errdefer if (x.ctx != null) {
            _ = mlx.mlx_array_free(x);
        };
        try mlx.check(mlx.mlx_astype(&x, patches, .bfloat16, self.s));

        // patch_embed (Linear) + interpolated pos_embed.
        {
            const pe = try self.denseLinear(x, self.patch_w, self.patch_b, null);
            _ = mlx.mlx_array_free(x);
            x = pe;
        }
        {
            const pos = try self.posEmbedInterpolate(grid_h, grid_w);
            defer _ = mlx.mlx_array_free(pos);
            var added = mlx.mlx_array_new();
            try mlx.check(mlx.mlx_add(&added, x, pos, self.s));
            _ = mlx.mlx_array_free(x);
            x = added;
        }

        const rope = try self.buildVisionRope(grid_h, grid_w);
        defer _ = mlx.mlx_array_free(rope.cos);
        defer _ = mlx.mlx_array_free(rope.sin);

        var dt = mlx.DtypeTrace.begin("qwen3vl-vision", x, if (self.blocks.len > 0 and self.blocks[0].qkv_w.ctx != null) self.blocks[0].qkv_w else null);
        for (self.blocks, 0..) |blk, block_idx| {
            // Attention residual.
            {
                const normed = try self.layerNorm6(x, blk.norm1_w, blk.norm1_b);
                defer _ = mlx.mlx_array_free(normed);
                const attn = try self.attention(normed, blk, rope.cos, rope.sin, n);
                defer _ = mlx.mlx_array_free(attn);
                var h = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_add(&h, x, attn, self.s));
                _ = mlx.mlx_array_free(x);
                x = h;
            }
            // MLP residual.
            {
                const normed = try self.layerNorm6(x, blk.norm2_w, blk.norm2_b);
                defer _ = mlx.mlx_array_free(normed);
                const fc1 = try self.denseLinear(normed, blk.fc1_w, blk.fc1_b, blk.fc1_q);
                defer _ = mlx.mlx_array_free(fc1);
                const act = try self.geluTanh(fc1);
                defer _ = mlx.mlx_array_free(act);
                const fc2 = try self.denseLinear(act, blk.fc2_w, blk.fc2_b, blk.fc2_q);
                defer _ = mlx.mlx_array_free(fc2);
                var h = mlx.mlx_array_new();
                try mlx.check(mlx.mlx_add(&h, x, fc2, self.s));
                _ = mlx.mlx_array_free(x);
                x = h;
            }
            dt.layer(x, block_idx);
            if (self.eval_per_block) try mlx.check(mlx.mlx_array_eval(x));
        }
        dt.end(x);

        // Merger: LayerNorm(hidden) → reshape [N/merge², hidden·merge²] → fc2(gelu(fc1)).
        const normed = try self.layerNorm6(x, self.merger_norm_w, self.merger_norm_b);
        _ = mlx.mlx_array_free(x);
        x = .{ .ctx = null };
        defer _ = mlx.mlx_array_free(normed);
        const merge2: c_int = @intCast(self.merge * self.merge);
        const n_merged = @divExact(n, merge2);
        var grouped = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(grouped);
        const gshape = [_]c_int{ n_merged, @intCast(self.hidden * self.merge * self.merge) };
        try mlx.check(mlx.mlx_reshape(&grouped, normed, &gshape, 2, self.s));
        const m1 = try self.denseLinear(grouped, self.merger_fc1_w, self.merger_fc1_b, self.merger_fc1_q);
        defer _ = mlx.mlx_array_free(m1);
        const ma = try self.geluExact(m1);
        defer _ = mlx.mlx_array_free(ma);
        const m2 = try self.denseLinear(ma, self.merger_fc2_w, self.merger_fc2_b, self.merger_fc2_q);
        defer _ = mlx.mlx_array_free(m2);
        // [N_merged, out_hidden] → [1, N_merged, out_hidden].
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        const oshape = [_]c_int{ 1, n_merged, @intCast(self.out_hidden) };
        try mlx.check(mlx.mlx_reshape(&out, m2, &oshape, 3, self.s));
        // Images queued lazily would hold their scratch together.
        if (self.eval_per_block) try mlx.check(mlx.mlx_array_eval(out));
        return out;
    }

    /// Encode one VIDEO. `patches` is the concatenation of `grid_t` temporal-
    /// patch groups' pixel_values (see `buildPixelValuesVideo`), each group's
    /// `grid_h*grid_w` rows packed contiguously. mlx-vlm's `cu_seqlens`
    /// boundaries fall exactly at temporal-patch-group edges — the ViT never
    /// attends across frames — so a group is encoded by calling the existing,
    /// UNCHANGED single-group `forward` (pos-embed and vision-rope are spatial
    /// only and already correct per group), concatenating the merged token
    /// outputs along the token axis.
    pub fn forwardVideo(self: *QwenVision, patches: mlx.mlx_array, grid_t: u32, grid_h: u32, grid_w: u32) !mlx.mlx_array {
        const run: ?mlx.engine.Makers = if (self.own) mlx.engine.makers(true) else null;
        defer if (run) |made| made.end();
        std.debug.assert(grid_t > 0);
        if (grid_t == 1) return self.forward(patches, grid_h, grid_w);

        const n_per_group: c_int = @intCast(grid_h * grid_w);
        const pshape = mlx.getShape(patches);
        std.debug.assert(pshape.len == 2);
        const feat = pshape[1];

        var parts = try self.allocator.alloc(mlx.mlx_array, grid_t);
        defer self.allocator.free(parts);
        var built: usize = 0;
        defer for (parts[0..built]) |p| {
            _ = mlx.mlx_array_free(p);
        };

        var t: u32 = 0;
        while (t < grid_t) : (t += 1) {
            var group = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(group);
            const ti: c_int = @intCast(t);
            const start = [_]c_int{ ti * n_per_group, 0 };
            const stop = [_]c_int{ (ti + 1) * n_per_group, feat };
            const strides = [_]c_int{ 1, 1 };
            try mlx.check(mlx.mlx_slice(&group, patches, &start, 2, &stop, 2, &strides, 2, self.s));
            parts[t] = try self.forward(group, grid_h, grid_w);
            built += 1;
        }

        const cat_vec = mlx.mlx_vector_array_new_data(parts.ptr, parts.len);
        defer _ = mlx.mlx_vector_array_free(cat_vec);
        var out = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_concatenate_axis(&out, cat_vec, 1, self.s));
        return out;
    }
};

fn getWeightLocal(weights: *const Weights, buf: *[256]u8, name: []const u8) ?mlx.mlx_array {
    _ = buf;
    return weights.get(name);
}

fn fmtLayer(buf: *[256]u8, prefix: []const u8, layer: usize, suffix: []const u8) []const u8 {
    return std.fmt.bufPrint(buf, "{s}blocks.{d}.{s}", .{ prefix, layer, suffix }) catch unreachable;
}

fn fmtKey(buf: *[256]u8, prefix: []const u8, suffix: []const u8) []const u8 {
    return std.fmt.bufPrint(buf, "{s}{s}", .{ prefix, suffix }) catch unreachable;
}

/// Tower spellings we serve, most common first. Qwen3-VL checkpoints say
/// `vision_tower.`; avlp12's Qwen3.8 "Alis" packs ship the same 333 tensors
/// under `model.visual.` (pure rename, substructure identical).
pub const VISION_PREFIXES = [_][]const u8{ "vision_tower.", "model.visual." };

/// Stored axis order of `patch_embed.proj.weight`. mlx_lm's Conv3d writes
/// channels LAST (`[out, kT, ps, ps, Cin]`); a straight torch export keeps
/// channels FIRST (`[out, Cin, kT, ps, ps]` — avlp12's Alis packs). Reading
/// one as the other produces a running tower that describes every image as
/// black-and-white stripes, so the layout is DERIVED from the shape.
pub const PatchProjLayout = enum { channels_last, channels_first };

pub fn patchProjLayout(shape: []const c_int, temporal_patch: u32, patch: u32) ?PatchProjLayout {
    if (shape.len != 5 or temporal_patch == 0 or patch == 0) return null;
    const tps: c_int = @intCast(temporal_patch);
    const ps: c_int = @intCast(patch);
    if (shape[1] == tps and shape[2] == ps and shape[3] == ps) return .channels_last;
    if (shape[2] == tps and shape[3] == ps and shape[4] == ps) return .channels_first;
    return null;
}

/// Resolve the tower prefix by PROBING the loaded weights (model.resolveWeightPrefix
/// pattern) — null when no spelling is present, which is what disables vision.
pub fn resolveVisionPrefix(weights: *const Weights) ?[]const u8 {
    var buf: [256]u8 = undefined;
    for (VISION_PREFIXES) |p| {
        if (weights.get(fmtKey(&buf, p, "patch_embed.proj.weight")) != null) return p;
    }
    return null;
}

/// True when `key` belongs to any supported Qwen vision tower prefix (`vision_tower.` or `model.visual.`).
pub fn isVisionKey(key: []const u8) bool {
    for (VISION_PREFIXES) |p| if (std.mem.startsWith(u8, key, p)) return true;
    return false;
}

fn isVisionKeyFilter(key: []const u8, _: void) bool {
    return isVisionKey(key);
}

/// Zero-I/O prefix probe against an open `CheckpointCatalog`.
pub fn resolveCatalogPrefix(catalog: *const catalog_mod.CheckpointCatalog) ?[]const u8 {
    var buf: [256]u8 = undefined;
    for (VISION_PREFIXES) |p| {
        if (catalog.hasWeight(fmtKey(&buf, p, "patch_embed.proj.weight"))) return p;
    }
    return null;
}

/// Zero-I/O check whether the checkpoint catalog ships a Qwen vision tower (`patch_embed.proj.weight` under
/// `VISION_PREFIXES`) for `config` (works identically for `qwen4_exp` and `qwen4_moe`).
pub fn hasVisionWeights(catalog: *const catalog_mod.CheckpointCatalog, config: *const ModelConfig) bool {
    if (!config.qwen_vision) return false;
    return resolveCatalogPrefix(catalog) != null;
}

/// Exact peak dynamic-attach bytes `B_attach` computed from `catalog` (zero I/O):
/// - Default affine-8: unpinned slab-packed kept tensors + requantized Q8 slabs + peak transient BF16 source
///   (e.g. `~639 MB` on 27L Qwen3.8-Flash-Next including transient `merger.linear_fc1.weight`).
/// - `--vision-bf16`: unpinned slab-packed BF16 tower + optional `channels_last` `patch_embed` transpose
///   (e.g. `~898 MB` on 27L Qwen3.8-Flash-Next).
/// - Returns `null` when vision weights are absent or `config.qwen_vision` is false.
pub fn visionAttachBytes(catalog: *const catalog_mod.CheckpointCatalog, config: *const ModelConfig, vision_bf16: bool) ?u64 {
    if (!config.qwen_vision) return null;
    const prefix = resolveCatalogPrefix(catalog) orelse return null;
    const page: u64 = @intCast(expert_io.pageSize());
    const SlabAcc = struct {
        total: u64 = 0,
        cur: u64 = 0,

        fn add(self: *@This(), nbytes: u64, pg: u64) void {
            if (nbytes == 0) return;
            if (!model_weights.WeightArena.packsSize(@intCast(@min(nbytes, std.math.maxInt(usize))))) {
                self.total +|= expert_io.pageRoundUp(nbytes);
                return;
            }
            const aligned = std.mem.alignForward(u64, nbytes, model_weights.WeightArena.suballoc_align);
            if (self.cur > 0 and (self.cur > model_weights.WeightArena.max_slab_bytes or aligned > model_weights.WeightArena.max_slab_bytes - self.cur)) {
                self.total +|= std.mem.alignForward(u64, self.cur, pg);
                self.cur = 0;
            }
            self.cur +|= aligned;
        }

        fn finish(self: *@This(), pg: u64) u64 {
            if (self.cur > 0) self.total +|= std.mem.alignForward(u64, self.cur, pg);
            self.cur = 0;
            return self.total;
        }
    };

    var kept: SlabAcc = .{};
    var quant: SlabAcc = .{};
    var max_transient: u64 = 0;
    var chunk_raw: u64 = 0;
    var chunk_paged: u64 = 0;
    var has_chunk = false;
    var found: usize = 0;
    for (catalog.tensors) |*entry| {
        if (catalog.get(entry.name) != entry) continue;
        if (!std.mem.startsWith(u8, entry.name, prefix)) continue;
        found += 1;
        if (!vision_bf16 and entry.ndim == 2) {
            const dims = entry.shapeSlice();
            if (quantGroupAtLoad(entry.name, entry.wire_dtype == .bf16, dims)) |group| {
                const w_bytes: u64 = dims[0] * dims[1] * common.QUANT_BITS / 8;
                const side_bytes: u64 = 2 * dims[0] * (dims[1] / group);
                quant.add(w_bytes, page);
                quant.add(side_bytes, page);
                quant.add(side_bytes, page);
                if (std.mem.endsWith(u8, entry.name, "merger.linear_fc1.weight")) {
                    if (has_chunk and chunk_raw +| entry.nbytes > DYNAMIC_REQUANT_CHUNK_BYTES) {
                        max_transient = @max(max_transient, chunk_paged);
                        chunk_raw = 0;
                        chunk_paged = 0;
                        has_chunk = false;
                    }
                    chunk_raw +|= entry.nbytes;
                    chunk_paged +|= expert_io.pageRoundUp(entry.nbytes);
                    has_chunk = true;
                }
                continue;
            }
        }
        kept.add(entry.nbytes, page);
        if (entry.ndim == 5 and std.mem.endsWith(u8, entry.name, "patch_embed.proj.weight")) {
            var sh: [catalog_mod.MAX_DIMS]c_int = undefined;
            if (patchProjLayout(entry.shapeCInt(&sh), config.qv_temporal_patch, config.qv_patch) == .channels_last) {
                max_transient = @max(max_transient, expert_io.pageRoundUp(entry.nbytes));
            }
        }
    }
    if (found == 0) return null;
    if (!vision_bf16) {
        // Mirror attachDynamic's greedy DYNAMIC_REQUANT_CHUNK_BYTES batching (merger.linear_fc1.weight first).
        for (catalog.tensors) |*entry| {
            if (catalog.get(entry.name) != entry) continue;
            if (!std.mem.startsWith(u8, entry.name, prefix)) continue;
            if (entry.ndim != 2) continue;
            if (std.mem.endsWith(u8, entry.name, "merger.linear_fc1.weight")) continue;
            if (quantGroupAtLoad(entry.name, entry.wire_dtype == .bf16, entry.shapeSlice()) == null) continue;
            const b = entry.nbytes;
            if (has_chunk and chunk_raw +| b > DYNAMIC_REQUANT_CHUNK_BYTES) {
                max_transient = @max(max_transient, chunk_paged);
                chunk_raw = 0;
                chunk_paged = 0;
                has_chunk = false;
            }
            chunk_raw +|= b;
            chunk_paged +|= expert_io.pageRoundUp(b);
            has_chunk = true;
        }
        if (has_chunk) max_transient = @max(max_transient, chunk_paged);
    }
    return kept.finish(page) +| quant.finish(page) +| max_transient;
}

test "qwen vision tower prefix and patch_embed layout are PROBED, not hardcoded" {
    const allocator = std.testing.allocator;
    const put = struct {
        fn add(w: *Weights, alloc: std.mem.Allocator, key: []const u8) !void {
            const k = try alloc.dupe(u8, key);
            try w.map.put(k, mlx.mlx_array_new());
        }
    }.add;

    // Qwen3-VL spelling.
    {
        var w = Weights.init(allocator);
        defer w.deinit();
        try put(&w, allocator, "vision_tower.patch_embed.proj.weight");
        try std.testing.expectEqualStrings("vision_tower.", resolveVisionPrefix(&w).?);
    }
    // avlp12 Alis spelling (live: vision silently disabled, 0.92 GB dead weight).
    {
        var w = Weights.init(allocator);
        defer w.deinit();
        try put(&w, allocator, "model.visual.patch_embed.proj.weight");
        try std.testing.expectEqualStrings("model.visual.", resolveVisionPrefix(&w).?);
    }
    // No tower (text-only pack, or --no-vision dropped it) → vision disabled.
    {
        var w = Weights.init(allocator);
        defer w.deinit();
        try put(&w, allocator, "model.layers.0.self_attn.q_proj.weight");
        try std.testing.expect(resolveVisionPrefix(&w) == null);
    }
    // patch_embed.proj axis order is derived from the shape, not assumed.
    {
        // mlx-community/Qwen3.5-0.8B-MLX-4bit
        try std.testing.expectEqual(PatchProjLayout.channels_last, patchProjLayout(&.{ 768, 2, 16, 16, 3 }, 2, 16).?);
        // avlp12/Qwen3.8-27B-Alis-MLX-4bit
        try std.testing.expectEqual(PatchProjLayout.channels_first, patchProjLayout(&.{ 1152, 3, 2, 16, 16 }, 2, 16).?);
        try std.testing.expect(patchProjLayout(&.{ 1152, 3, 2, 16 }, 2, 16) == null);
        try std.testing.expect(patchProjLayout(&.{ 1152, 5, 5, 5, 5 }, 2, 16) == null);
    }
    // Layer keys are built from the RESOLVED prefix.
    {
        var buf: [256]u8 = undefined;
        try std.testing.expectEqualStrings(
            "model.visual.blocks.7.attn.qkv.weight",
            fmtLayer(&buf, "model.visual.", 7, "attn.qkv.weight"),
        );
    }
}

fn readBinF32(io: std.Io, alloc: std.mem.Allocator, path: []const u8) ![]f32 {
    const file = try std.Io.Dir.openFileAbsolute(io, path, .{});
    defer file.close(io);
    var buf: [4096]u8 = undefined;
    var rs = file.reader(io, &buf);
    const bytes = try rs.interface.allocRemaining(alloc, .limited(256 * 1024 * 1024));
    // Reinterpret the raw little-endian float32 payload.
    const n = bytes.len / 4;
    const out = try alloc.alloc(f32, n);
    @memcpy(std.mem.sliceAsBytes(out), bytes[0 .. n * 4]);
    alloc.free(bytes);
    return out;
}

fn readBinU8(io: std.Io, alloc: std.mem.Allocator, path: []const u8, max_bytes: usize) ![]u8 {
    const file = try std.Io.Dir.openFileAbsolute(io, path, .{});
    defer file.close(io);
    var buf: [4096]u8 = undefined;
    var rs = file.reader(io, &buf);
    return rs.interface.allocRemaining(alloc, .limited(max_bytes));
}

test "qwen preprocessing parity vs reference pixel_values (QWEN_PREPROCESS_FIXTURE)" {
    const fixture_raw = std.c.getenv("QWEN_PREPROCESS_FIXTURE") orelse return error.SkipZigTest;
    const fixture = std.mem.span(fixture_raw);
    const io = std.testing.io;
    const allocator = std.testing.allocator;

    const manifest_path = try std.fmt.allocPrint(allocator, "{s}/manifest.json", .{fixture});
    defer allocator.free(manifest_path);
    const manifest_bytes = try readBinU8(io, allocator, manifest_path, 1024 * 1024);
    defer allocator.free(manifest_bytes);
    const parsed = try std.json.parseFromSlice(std.json.Value, allocator, manifest_bytes, .{});
    defer parsed.deinit();
    const root = parsed.value.object;

    const source_h: u32 = @intCast(root.get("source_height").?.integer);
    const source_w: u32 = @intCast(root.get("source_width").?.integer);
    const resized_h: u32 = @intCast(root.get("resized_height").?.integer);
    const resized_w: u32 = @intCast(root.get("resized_width").?.integer);
    const patch: u32 = @intCast(root.get("patch_size").?.integer);
    const tps: u32 = @intCast(root.get("temporal_patch_size").?.integer);
    const merge: u32 = @intCast(root.get("merge_size").?.integer);
    const min_pixels: u32 = @intCast(root.get("min_pixels").?.integer);
    const max_pixels: u32 = @intCast(root.get("max_pixels").?.integer);
    const expected_len: usize = @intCast(root.get("pixel_values_length").?.integer);

    const source_path = try std.fmt.allocPrint(allocator, "{s}/source_rgb.bin", .{fixture});
    defer allocator.free(source_path);
    const source = try readBinU8(io, allocator, source_path, 256 * 1024 * 1024);
    defer allocator.free(source);
    try std.testing.expectEqual(@as(usize, source_h) * source_w * 3, source.len);

    const reference_path = try std.fmt.allocPrint(allocator, "{s}/pixel_values.bin", .{fixture});
    defer allocator.free(reference_path);
    const reference = try readBinF32(io, allocator, reference_path);
    defer allocator.free(reference);
    try std.testing.expectEqual(expected_len, reference.len);

    const factor = patch * merge;
    const resized = common.smartResizeImage(source_h, source_w, factor, min_pixels, max_pixels);
    try std.testing.expectEqual(resized_h, resized.h);
    try std.testing.expectEqual(resized_w, resized.w);

    const plane: usize = @as(usize, resized.h) * resized.w;
    const chw = try allocator.alloc(f32, 3 * plane);
    defer allocator.free(chw);
    try common.resizeRgbBicubicNormalizedChw(allocator, chw, source, source_h, source_w, resized.h, resized.w);

    const actual = try allocator.alloc(f32, reference.len);
    defer allocator.free(actual);
    common.buildPixelValues(actual, chw, 3, resized.h, resized.w, patch, tps, merge);

    var max_abs: f32 = 0.0;
    var sum_abs: f64 = 0.0;
    var over_point_one: usize = 0;
    for (actual, reference) |got, want| {
        const diff = @abs(got - want);
        max_abs = @max(max_abs, diff);
        sum_abs += diff;
        if (diff > 0.10) over_point_one += 1;
    }
    const mean_abs = sum_abs / @as(f64, @floatFromInt(actual.len));
    const fraction_over_point_one =
        @as(f64, @floatFromInt(over_point_one)) / @as(f64, @floatFromInt(actual.len));
    errdefer std.debug.print(
        "qwen preprocessing parity: max_abs={d:.6} mean_abs={d:.6} over_0.10={d:.4}%\n",
        .{ max_abs, mean_abs, fraction_over_point_one * 100.0 },
    );
    try std.testing.expect(max_abs < 0.30);
    try std.testing.expect(mean_abs < 0.005);
    try std.testing.expect(fraction_over_point_one < 0.002);
}

// Live parity vs the mlx-vlm reference vision tower. Feeds the REFERENCE's own
// pixel_values straight into QwenVision (isolating the ViT math from the
// preprocessing), then compares post-merger embeddings. Build the fixture first:
//   python3 tests/qwen4/build_qwen_vision_fixture.py --model <dir> --image <img> --out <fix>
// then run via tests/qwen4/test_qwen_vision_parity.sh (sets the env vars below).
test "qwen vision parity vs reference embeddings (QWEN_VISION_TEST_MODEL)" {
    const model_raw = std.c.getenv("QWEN_VISION_TEST_MODEL") orelse return error.SkipZigTest;
    const fix_raw = std.c.getenv("QWEN_VISION_FIXTURE") orelse return error.SkipZigTest;
    const gh_raw = std.c.getenv("QV_GH") orelse return error.SkipZigTest;
    const gw_raw = std.c.getenv("QV_GW") orelse return error.SkipZigTest;
    const dir = std.mem.sliceTo(model_raw, 0);
    const fix = std.mem.sliceTo(fix_raw, 0);
    if (dir.len == 0 or fix.len == 0) return error.SkipZigTest;
    const grid_h = try std.fmt.parseInt(u32, std.mem.sliceTo(gh_raw, 0), 10);
    const grid_w = try std.fmt.parseInt(u32, std.mem.sliceTo(gw_raw, 0), 10);

    const alloc = std.testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();

    const config = try model_parse.parseConfig(io, alloc, dir);
    try std.testing.expect(config.qwen_vision);
    var weights = try model_weights.loadWeightsWithVision(io, alloc, dir);
    defer weights.deinit();
    var qv = try QwenVision.init(alloc, config, &weights);
    defer qv.deinit();

    // Reference pixel_values [N, C*tps*ps*ps] and post-merger embeddings.
    const px_path = try std.fmt.allocPrint(alloc, "{s}/pixel_values.bin", .{fix});
    defer alloc.free(px_path);
    const ref_path = try std.fmt.allocPrint(alloc, "{s}/ref_embeds.bin", .{fix});
    defer alloc.free(ref_path);
    const px = try readBinF32(io, alloc, px_path);
    defer alloc.free(px);
    const ref = try readBinF32(io, alloc, ref_path);
    defer alloc.free(ref);

    const n = grid_h * grid_w;
    const feat = px.len / n;
    const px_shape = [_]c_int{ @intCast(n), @intCast(feat) };
    const px_arr = mlx.mlx_array_new_data(px.ptr, &px_shape, 2, .float32);
    defer _ = mlx.mlx_array_free(px_arr);

    const out = try qv.forward(px_arr, grid_h, grid_w);
    defer _ = mlx.mlx_array_free(out);
    var out_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out_f32);
    try mlx.check(mlx.mlx_astype(&out_f32, out, .float32, qv.s));
    try mlx.check(mlx.mlx_array_eval(out_f32));
    const od = mlx.mlx_array_data_float32(out_f32) orelse return error.TestUnexpectedNullData;

    try std.testing.expectEqual(ref.len, n / 4 * config.qv_out_hidden);
    const dim = config.qv_out_hidden;
    var max_abs: f32 = 0;
    var max_idx: usize = 0;
    var sum_abs: f64 = 0;
    var gt_010: usize = 0;
    var gt_030: usize = 0;
    // Per-token max diff to see clustering (a structural bug clusters by token).
    var worst_tok_diff: f64 = 0;
    var worst_tok: usize = 0;
    var tok_sum: f64 = 0;
    var cur_tok: usize = 0;
    for (0..ref.len) |i| {
        const d = @abs(od[i] - ref[i]);
        if (d > max_abs) {
            max_abs = d;
            max_idx = i;
        }
        if (d > 0.10) gt_010 += 1;
        if (d > 0.30) gt_030 += 1;
        sum_abs += d;
        const tok = i / dim;
        if (tok != cur_tok) {
            if (tok_sum > worst_tok_diff) {
                worst_tok_diff = tok_sum;
                worst_tok = cur_tok;
            }
            tok_sum = 0;
            cur_tok = tok;
        }
        tok_sum += d;
    }
    const mean_abs = sum_abs / @as(f64, @floatFromInt(ref.len));
    errdefer std.debug.print("\nqwen vision parity: max_abs={d:.5} mean_abs={d:.6} (N_merged={d}, dim={d})\n", .{ max_abs, mean_abs, n / 4, dim });
    errdefer std.debug.print("  max@ token={d} chan={d} ours={d:.4} ref={d:.4}\n", .{ max_idx / dim, max_idx % dim, od[max_idx], ref[max_idx] });
    errdefer std.debug.print("  diffs>0.10: {d}/{d}  diffs>0.30: {d}  worst-token meanrow-diff token={d} sum={d:.3}\n", .{ gt_010, ref.len, gt_030, worst_tok, worst_tok_diff / @as(f64, @floatFromInt(dim)) });
    // bf16 ViT through 12 blocks with different reduction orders than the
    // reference: tolerate accumulated rounding + a handful of outliers, catch
    // real bugs (a structural bug blows up mean_abs by 10-100x).
    try std.testing.expect(mean_abs < 0.02);
    try std.testing.expect(gt_030 < ref.len / 1000); // <0.1% of elements may exceed 0.30
}

test "qwen forwardVideo == per-group forward()+concat (self-consistency)" {
    // No hermetic reference exists for ViT-forward CORRECTNESS (that needs a
    // trained checkpoint — see the QWEN_VISION_TEST_MODEL-gated parity test
    // above). What IS hermetically checkable, and what's new in this task, is
    // the forwardVideo WRAPPER: does it slice `grid_t` temporal-patch groups
    // out of the concatenated patches array and route each through the
    // existing, unmodified single-group `forward` correctly? This builds a
    // tiny synthetic tower (weight VALUES are arbitrary) and asserts
    // forwardVideo(3 groups) is bit-identical to manually slicing+forward()ing
    // each group and concatenating — the exact operation forwardVideo performs
    // internally, so any slicing/indexing bug in the wrapper shows up here.
    const a = std.testing.allocator;
    const s = mlx.engine.stream();

    const mkArr = struct {
        fn f(shape: []const c_int, val_base: f32) mlx.mlx_array {
            var buf: [64]f32 = undefined;
            var total: usize = 1;
            for (shape) |d| total *= @intCast(d);
            for (0..total) |i| buf[i] = val_base + @as(f32, @floatFromInt(i)) * 0.01;
            return mlx.mlx_array_new_data(&buf, shape.ptr, @intCast(shape.len), .float32);
        }
    }.f;

    // hidden=4, 1 head of head_dim=4, depth=1, merge=1 (no reduction — keeps
    // token counts trivial), grid 2x2 (n=4 patches/group) matching
    // num_grid_per_side=2 exactly (identity pos-embed interpolation).
    const hidden = [_]c_int{4};
    const hidden2 = [_]c_int{ 4, 4 };
    const qkv_w_shape = [_]c_int{ 12, 4 };
    const qkv_b_shape = [_]c_int{12};
    const patch_w_shape = [_]c_int{ 4, 1 };
    const pos_shape = [_]c_int{ 4, 4 };

    var qv = QwenVision{
        .s = s,
        .allocator = a,
        .depth = 1,
        .hidden = 4,
        .heads = 1,
        .head_dim = 4,
        .intermediate = 8,
        .merge = 1,
        .num_grid_per_side = 2,
        .out_hidden = 4,
        .patch_w = mkArr(&patch_w_shape, 0.1),
        .patch_b = mkArr(&hidden, 0.0),
        .pos_embed = mkArr(&pos_shape, 0.2),
        .blocks = try a.alloc(QBlock, 1),
        .merger_norm_w = mkArr(&hidden, 1.0),
        .merger_norm_b = mkArr(&hidden, 0.0),
        .merger_fc1_w = mkArr(&hidden2, 0.05),
        .merger_fc1_b = mkArr(&hidden, 0.0),
        .merger_fc2_w = mkArr(&hidden2, 0.05),
        .merger_fc2_b = mkArr(&hidden, 0.0),
    };
    qv.blocks[0] = .{
        .norm1_w = mkArr(&hidden, 1.0),
        .norm1_b = mkArr(&hidden, 0.0),
        .norm2_w = mkArr(&hidden, 1.0),
        .norm2_b = mkArr(&hidden, 0.0),
        .qkv_w = mkArr(&qkv_w_shape, 0.03),
        .qkv_b = mkArr(&qkv_b_shape, 0.0),
        .proj_w = mkArr(&hidden2, 0.04),
        .proj_b = mkArr(&hidden, 0.0),
        .fc1_w = mkArr(&hidden2, 0.02),
        .fc1_b = mkArr(&hidden, 0.0),
        .fc2_w = mkArr(&hidden2, 0.02),
        .fc2_b = mkArr(&hidden, 0.0),
    };
    defer {
        _ = mlx.mlx_array_free(qv.patch_w);
        _ = mlx.mlx_array_free(qv.patch_b);
        _ = mlx.mlx_array_free(qv.pos_embed);
        _ = mlx.mlx_array_free(qv.merger_norm_w);
        _ = mlx.mlx_array_free(qv.merger_norm_b);
        _ = mlx.mlx_array_free(qv.merger_fc1_w);
        _ = mlx.mlx_array_free(qv.merger_fc1_b);
        _ = mlx.mlx_array_free(qv.merger_fc2_w);
        _ = mlx.mlx_array_free(qv.merger_fc2_b);
        for (qv.blocks) |b| {
            _ = mlx.mlx_array_free(b.norm1_w);
            _ = mlx.mlx_array_free(b.norm1_b);
            _ = mlx.mlx_array_free(b.norm2_w);
            _ = mlx.mlx_array_free(b.norm2_b);
            _ = mlx.mlx_array_free(b.qkv_w);
            _ = mlx.mlx_array_free(b.qkv_b);
            _ = mlx.mlx_array_free(b.proj_w);
            _ = mlx.mlx_array_free(b.proj_b);
            _ = mlx.mlx_array_free(b.fc1_w);
            _ = mlx.mlx_array_free(b.fc1_b);
            _ = mlx.mlx_array_free(b.fc2_w);
            _ = mlx.mlx_array_free(b.fc2_b);
        }
        a.free(qv.blocks);
    }

    // grid_t=3 groups of a 2x2 grid (n=4 patches/group, feat=1) — 12 rows total.
    const grid_t: u32 = 3;
    const n_per_group: usize = 4;
    var patches_buf: [12]f32 = undefined;
    for (0..12) |i| patches_buf[i] = @as(f32, @floatFromInt(i)) * 0.1;
    const all_shape = [_]c_int{ 12, 1 };
    const patches_all = mlx.mlx_array_new_data(&patches_buf, &all_shape, 2, .float32);
    defer _ = mlx.mlx_array_free(patches_all);

    const out_video = try qv.forwardVideo(patches_all, grid_t, 2, 2);
    defer _ = mlx.mlx_array_free(out_video);

    // Manual reference: slice each group from the SAME source buffer, call
    // forward() directly, concatenate along the token axis.
    var manual_parts: [3]mlx.mlx_array = undefined;
    for (0..grid_t) |g| {
        const group_shape = [_]c_int{ @intCast(n_per_group), 1 };
        const group_arr = mlx.mlx_array_new_data(patches_buf[g * n_per_group ..].ptr, &group_shape, 2, .float32);
        defer _ = mlx.mlx_array_free(group_arr);
        manual_parts[g] = try qv.forward(group_arr, 2, 2);
    }
    defer for (manual_parts) |p| {
        _ = mlx.mlx_array_free(p);
    };
    const cat_vec = mlx.mlx_vector_array_new_data(&manual_parts, manual_parts.len);
    defer _ = mlx.mlx_vector_array_free(cat_vec);
    var out_manual = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(out_manual);
    try mlx.check(mlx.mlx_concatenate_axis(&out_manual, cat_vec, 1, s));

    var v_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(v_f32);
    try mlx.check(mlx.mlx_astype(&v_f32, out_video, .float32, s));
    try mlx.check(mlx.mlx_array_eval(v_f32));
    var m_f32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(m_f32);
    try mlx.check(mlx.mlx_astype(&m_f32, out_manual, .float32, s));
    try mlx.check(mlx.mlx_array_eval(m_f32));

    const v_shape = mlx.getShape(v_f32);
    const m_shape = mlx.getShape(m_f32);
    try std.testing.expectEqualSlices(c_int, m_shape, v_shape);
    try std.testing.expectEqual(@as(c_int, 1), v_shape[0]);
    try std.testing.expectEqual(@as(c_int, 12), v_shape[1]); // 3 groups × 4 merged tokens (merge=1)

    const v_data = mlx.mlx_array_data_float32(v_f32) orelse return error.TestUnexpectedNullData;
    const m_data = mlx.mlx_array_data_float32(m_f32) orelse return error.TestUnexpectedNullData;
    const total: usize = 12 * 4; // tokens × out_hidden
    try std.testing.expectEqualSlices(f32, m_data[0..total], v_data[0..total]);
}

test "qwen encodeScratchBytes covers Cooler pool peaks monotonically without the N^2 formula's over-bill" {
    // Qwen3.8-Flash-Next tower (heads 16, head_dim 72, hidden 1152, intermediate 4304).
    const config = servedTowerConfig(27, 1152, 16, 4304, 2560, 2304);
    try std.testing.expectEqual(@as(u64, 0), encodeScratchBytes(&config, 0));
    const margin = @import("../billing/policy.zig").BILL_MARGIN_BYTES;
    // Served widths: Cooler bills chunked query-row sheets (`ATTN_QUERY_ROWS`) + pool classes + margin,
    // staying strictly monotonic and well below the legacy N^2 lazy-graph peaks at large image sizes.
    const widths = [_][2]u64{
        .{ 196, 20_291_266 },
        .{ 3772, 1_089_716_258 },
        .{ 8160, 4_414_259_224 },
        .{ 9216, 5_608_341_528 },
    };
    var prev: u64 = 0;
    for (widths) |m| {
        const held = EngineHeld.of(Widths.of(&config), ATTN_QUERY_ROWS, m[0]);
        const bill = encodeScratchBytes(&config, m[0]);
        try std.testing.expectEqual(held.kept() + margin, bill);
        try std.testing.expect(bill > prev);
        if (m[0] >= 1000) try std.testing.expect(bill < m[1]);
        prev = bill;
    }
}

test "qwen vision: on Sushi Cooler a 1536^2 image's encode bills a chunk of query rows' score sheets, never N^2" {
    const cfg = servedTowerConfig(27, 1152, 16, 4304, 2560, 2304);
    const n: u64 = 96 * 96;
    // Two sheets of one query chunk, [heads, rows, N] f32; the block's rows, 28 bytes a hidden channel a patch (bf16
    // residual, norm, qkv, roped q and k and chunk outputs; f32 q, k and v), within 32 at the pool's classes; and the
    // MLP's fc1 with its GELU's eight bf16 temporaries, 18 bytes an intermediate channel a patch.
    const sheet = 4 * @as(u64, cfg.qv_heads) * ATTN_QUERY_ROWS * n;
    const bound = 2 * sheet + 32 * @as(u64, cfg.qv_hidden) * n + 18 * @as(u64, cfg.qv_intermediate) * n + @import("../billing/policy.zig").BILL_MARGIN_BYTES;
    try std.testing.expect(encodeScratchBytes(&cfg, n) <= bound);
    try std.testing.expect(bound < 2 << 30);
}

test "qwen vision: the load requantizes the blocks' and merger's matrices to the widest group their input takes" {
    const pre = "vision_tower.";
    try std.testing.expectEqual(@as(?u32, 128), quantGroupAtLoad(pre ++ "blocks.0.attn.qkv.weight", true, &.{ 3456, 1152 }));
    try std.testing.expectEqual(@as(?u32, 128), quantGroupAtLoad(pre ++ "blocks.26.attn.proj.weight", true, &.{ 1152, 1152 }));
    try std.testing.expectEqual(@as(?u32, 128), quantGroupAtLoad(pre ++ "blocks.3.mlp.linear_fc1.weight", true, &.{ 4304, 1152 }));
    try std.testing.expectEqual(@as(?u32, 128), quantGroupAtLoad("model.visual.merger.linear_fc2.weight", true, &.{ 2560, 4608 }));
    try std.testing.expectEqual(@as(?u32, 64), quantGroupAtLoad(pre ++ "blocks.0.mlp.linear_fc2.weight", true, &.{ 128, 192 }));
    // `fc2` takes the 4304-wide MLP activation: not a whole 64, so it stays bf16.
    try std.testing.expectEqual(@as(?u32, null), quantGroupAtLoad(pre ++ "blocks.0.mlp.linear_fc2.weight", true, &.{ 1152, 4304 }));
    try std.testing.expectEqual(@as(?u32, null), quantGroupAtLoad(pre ++ "patch_embed.proj.weight", true, &.{ 1152, 2, 16, 16, 3 }));
    try std.testing.expectEqual(@as(?u32, null), quantGroupAtLoad(pre ++ "pos_embed.weight", true, &.{ 2304, 1152 }));
    try std.testing.expectEqual(@as(?u32, null), quantGroupAtLoad(pre ++ "blocks.0.attn.qkv.bias", true, &.{3456}));
    try std.testing.expectEqual(@as(?u32, null), quantGroupAtLoad(pre ++ "blocks.0.norm1.weight", true, &.{1152}));
    try std.testing.expectEqual(@as(?u32, null), quantGroupAtLoad(pre ++ "blocks.x.attn.qkv.weight", true, &.{ 3456, 1152 }));
    try std.testing.expectEqual(@as(?u32, null), quantGroupAtLoad(pre ++ "blocks.0.attn.qkv.weight", false, &.{ 3456, 1152 }));
    try std.testing.expectEqual(@as(?u32, null), quantGroupAtLoad("model.layers.0.self_attn.q_proj.weight", true, &.{ 4096, 2560 }));
}

const tiny_hidden: c_int = 128;
const tiny_inter: c_int = 192;

pub fn tinyConfig() ModelConfig {
    var cfg: ModelConfig = .{};
    cfg.qv_depth = 1;
    cfg.qv_hidden = 128;
    cfg.qv_heads = 2;
    cfg.qv_head_dim = 64;
    cfg.qv_intermediate = 192;
    cfg.qv_patch = 4;
    cfg.qv_temporal_patch = 2;
    cfg.qv_merge = 2;
    cfg.qv_num_pos_emb = 16;
    cfg.qv_out_hidden = 128;
    return cfg;
}

/// A synthetic Qwen3-VL tower (channels-first Conv3d, one block, merge 2): fc2 reads 192 wide, so it takes group 64.
pub fn tinyTower() !Weights {
    var w = Weights.init(std.testing.allocator);
    errdefer w.deinit();
    const h = tiny_hidden;
    const m: c_int = h * 4;
    const P = struct {
        name: []const u8,
        shape: []const c_int,
        scale: f32 = 0.08,
        base: f32 = 0,
    };
    const parts = [_]P{
        .{ .name = "patch_embed.proj.weight", .shape = &.{ h, 3, 2, 4, 4 } },
        .{ .name = "patch_embed.proj.bias", .shape = &.{h}, .scale = 0.05 },
        .{ .name = "pos_embed.weight", .shape = &.{ 16, h }, .scale = 0.1 },
        .{ .name = "blocks.0.norm1.weight", .shape = &.{h}, .scale = 0.1, .base = 1 },
        .{ .name = "blocks.0.norm1.bias", .shape = &.{h}, .scale = 0.05 },
        .{ .name = "blocks.0.norm2.weight", .shape = &.{h}, .scale = 0.1, .base = 1 },
        .{ .name = "blocks.0.norm2.bias", .shape = &.{h}, .scale = 0.05 },
        .{ .name = "blocks.0.attn.qkv.weight", .shape = &.{ 3 * h, h } },
        .{ .name = "blocks.0.attn.qkv.bias", .shape = &.{3 * h}, .scale = 0.05 },
        .{ .name = "blocks.0.attn.proj.weight", .shape = &.{ h, h } },
        .{ .name = "blocks.0.attn.proj.bias", .shape = &.{h}, .scale = 0.05 },
        .{ .name = "blocks.0.mlp.linear_fc1.weight", .shape = &.{ tiny_inter, h } },
        .{ .name = "blocks.0.mlp.linear_fc1.bias", .shape = &.{tiny_inter}, .scale = 0.05 },
        .{ .name = "blocks.0.mlp.linear_fc2.weight", .shape = &.{ h, tiny_inter } },
        .{ .name = "blocks.0.mlp.linear_fc2.bias", .shape = &.{h}, .scale = 0.05 },
        .{ .name = "merger.norm.weight", .shape = &.{h}, .scale = 0.1, .base = 1 },
        .{ .name = "merger.norm.bias", .shape = &.{h}, .scale = 0.05 },
        .{ .name = "merger.linear_fc1.weight", .shape = &.{ m, m } },
        .{ .name = "merger.linear_fc1.bias", .shape = &.{m}, .scale = 0.05 },
        .{ .name = "merger.linear_fc2.weight", .shape = &.{ h, m } },
        .{ .name = "merger.linear_fc2.bias", .shape = &.{h}, .scale = 0.05 },
    };
    var buf: [96]u8 = undefined;
    for (parts, 0..) |p, i| {
        const name = try std.fmt.bufPrint(&buf, "vision_tower.{s}", .{p.name});
        try common.putRandomBf16(std.testing.allocator, &w.map, name, p.shape, 100 + i, p.scale, p.base);
    }
    return w;
}

pub fn servedTowerConfig(depth: u32, hidden: u32, heads: u32, inter: u32, out_hidden: u32, num_pos: u32) ModelConfig {
    var cfg: ModelConfig = .{};
    cfg.qv_depth = depth;
    cfg.qv_hidden = hidden;
    cfg.qv_heads = heads;
    cfg.qv_head_dim = hidden / heads;
    cfg.qv_intermediate = inter;
    cfg.qv_patch = 4;
    cfg.qv_temporal_patch = 2;
    cfg.qv_merge = 2;
    cfg.qv_num_pos_emb = num_pos;
    cfg.qv_out_hidden = out_hidden;
    cfg.model_type = "qwen4_exp";
    cfg.expert_layout = .trellis_k4;
    cfg.expert_quant_codebook = .spec1;
    return cfg;
}

/// A synthetic Qwen3-VL tower of `cfg`'s widths (zero-filled bf16 tensors; channels-first Conv3d, patch 4, tps 2).
pub fn servedTower(cfg: ModelConfig) !Weights {
    const a = std.testing.allocator;
    var w = Weights.init(a);
    errdefer w.deinit();
    const h: c_int = @intCast(cfg.qv_hidden);
    const I: c_int = @intCast(cfg.qv_intermediate);
    const m: c_int = h * 4;
    const o: c_int = @intCast(cfg.qv_out_hidden);
    const P = struct { name: []const u8, shape: []const c_int };
    const top = [_]P{
        .{ .name = "patch_embed.proj.weight", .shape = &.{ h, 3, 2, 4, 4 } },
        .{ .name = "patch_embed.proj.bias", .shape = &.{h} },
        .{ .name = "pos_embed.weight", .shape = &.{ @intCast(cfg.qv_num_pos_emb), h } },
        .{ .name = "merger.norm.weight", .shape = &.{h} },
        .{ .name = "merger.norm.bias", .shape = &.{h} },
        .{ .name = "merger.linear_fc1.weight", .shape = &.{ m, m } },
        .{ .name = "merger.linear_fc1.bias", .shape = &.{m} },
        .{ .name = "merger.linear_fc2.weight", .shape = &.{ o, m } },
        .{ .name = "merger.linear_fc2.bias", .shape = &.{o} },
    };
    const blk = [_]P{
        .{ .name = "norm1.weight", .shape = &.{h} },
        .{ .name = "norm1.bias", .shape = &.{h} },
        .{ .name = "norm2.weight", .shape = &.{h} },
        .{ .name = "norm2.bias", .shape = &.{h} },
        .{ .name = "attn.qkv.weight", .shape = &.{ 3 * h, h } },
        .{ .name = "attn.qkv.bias", .shape = &.{3 * h} },
        .{ .name = "attn.proj.weight", .shape = &.{ h, h } },
        .{ .name = "attn.proj.bias", .shape = &.{h} },
        .{ .name = "mlp.linear_fc1.weight", .shape = &.{ I, h } },
        .{ .name = "mlp.linear_fc1.bias", .shape = &.{I} },
        .{ .name = "mlp.linear_fc2.weight", .shape = &.{ h, I } },
        .{ .name = "mlp.linear_fc2.bias", .shape = &.{h} },
    };
    var max_elems: usize = 0;
    for (top) |p| {
        var n: usize = 1;
        for (p.shape) |d| n *= @intCast(d);
        max_elems = @max(max_elems, n);
    }
    for (blk) |p| {
        var n: usize = 1;
        for (p.shape) |d| n *= @intCast(d);
        max_elems = @max(max_elems, n);
    }
    const zeros = try a.alloc(u16, max_elems);
    defer a.free(zeros);
    @memset(zeros, 0);
    var buf: [96]u8 = undefined;
    for (top) |p| {
        const name = try std.fmt.bufPrint(&buf, "vision_tower.{s}", .{p.name});
        const owned = try a.dupe(u8, name);
        errdefer a.free(owned);
        const arr = try mlx.newData(zeros.ptr, p.shape, .bfloat16);
        errdefer _ = mlx.mlx_array_free(arr);
        try w.map.put(owned, arr);
    }
    for (0..cfg.qv_depth) |b| {
        for (blk) |p| {
            const name = try std.fmt.bufPrint(&buf, "vision_tower.blocks.{d}.{s}", .{ b, p.name });
            const owned = try a.dupe(u8, name);
            errdefer a.free(owned);
            const arr = try mlx.newData(zeros.ptr, p.shape, .bfloat16);
            errdefer _ = mlx.mlx_array_free(arr);
            try w.map.put(owned, arr);
        }
    }
    return w;
}

pub fn servedPatches(n: usize, _: u64) !mlx.mlx_array {
    const a = std.testing.allocator;
    const px = try a.alloc(f32, n * 96);
    defer a.free(px);
    @memset(px, 0);
    return mlx.newData(px.ptr, &[_]c_int{ @intCast(n), 96 }, .float32);
}

/// `tinyTower` with every weight the engine's own tensor, as a Cooler load's weights are.
pub fn tinyTowerOnEngine() !Weights {
    var w = try tinyTower();
    errdefer w.deinit();
    const run = mlx.engine.makers(true);
    defer run.end();
    var it = w.map.iterator();
    while (it.next()) |e| {
        const src = e.value_ptr.*;
        try mlx.check(mlx.mlx_array_eval(src));
        const t = try mlx.newData(mlx.mlx_array_data_bfloat16(src).?, mlx.getShape(src), .bfloat16);
        _ = mlx.mlx_array_free(src);
        e.value_ptr.* = t;
    }
    return w;
}

test "qwen vision: requantized tower holds affine 8-bit codes, frees the bf16 copies and tracks the bf16 tower" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    var wq = try tinyTower();
    defer wq.deinit();
    var wb = try tinyTower();
    defer wb.deinit();
    const before = wq.count();
    var qq = try QwenVision.init(a, tinyConfig(), &wq);
    defer qq.deinit();
    var qb = try QwenVision.initWith(a, tinyConfig(), &wb, false);
    defer qb.deinit();

    // qkv, proj, fc1, fc2 and the merger's two: their bf16 entries leave the map, everything else stays.
    try std.testing.expectEqual(before - 6, wq.count());
    try std.testing.expectEqual(before, wb.count());
    try std.testing.expect(wq.get("vision_tower.blocks.0.attn.qkv.weight") == null and wq.get("vision_tower.merger.linear_fc2.weight") == null);
    try std.testing.expect(wq.get("vision_tower.patch_embed.proj.weight") != null and wq.get("vision_tower.blocks.0.attn.qkv.bias") != null);

    const blk = qq.blocks[0];
    const want = [_]struct { q: common.AffineLinear, out: u64, in: u64, group: u32 }{
        .{ .q = blk.qkv_q.?, .out = 384, .in = 128, .group = 128 },
        .{ .q = blk.fc2_q.?, .out = 128, .in = 192, .group = 64 },
        .{ .q = qq.merger_fc1_q.?, .out = 512, .in = 512, .group = 128 },
    };
    for (want) |c| {
        try std.testing.expectEqual(@as(u32, 8), c.q.bits);
        try std.testing.expectEqual(c.group, c.q.group_size);
        try std.testing.expectEqual(mlx.mlx_dtype.uint32, mlx.mlx_array_dtype(c.q.w));
        try std.testing.expectEqual(@as(c_int, @intCast(c.in / c.group)), mlx.getShape(c.q.scales)[1]);
        const bytes = mlx.mlx_array_size(c.q.w) * 4 + (mlx.mlx_array_size(c.q.scales) + mlx.mlx_array_size(c.q.biases)) * 2;
        try std.testing.expectEqual(common.quantizedBytes(c.out, c.in, c.group), bytes);
    }
    try std.testing.expect(qq.blocks[0].qkv_w.ctx == null and qb.blocks[0].qkv_q == null);

    var px: [16 * 96]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(5);
    for (&px) |*x| x.* = prng.random().float(f32) * 2 - 1;
    const patches = mlx.mlx_array_new_data(&px, &[_]c_int{ 16, 96 }, 2, .float32);
    defer _ = mlx.mlx_array_free(patches);
    const got = try qq.forward(patches, 4, 4);
    defer _ = mlx.mlx_array_free(got);
    const ref = try qb.forward(patches, 4, 4);
    defer _ = mlx.mlx_array_free(ref);
    const g = try common.gap(got, ref, qq.s);
    errdefer std.debug.print("[qwen-vision] tiny q8 vs bf16 cosine={d:.6}\n", .{g.cos});
    try std.testing.expect(g.cos > 0.999);
}

test "qwen vision: --vision-bf16 keeps bf16 matrices and matches the bf16 arm byte for byte" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    var wk = try tinyTower();
    defer wk.deinit();
    var wb = try tinyTower();
    defer wb.deinit();
    const before = wk.count();
    common.shared().vision_bf16 = true;
    defer common.shared().vision_bf16 = false;
    var qk = try QwenVision.init(a, tinyConfig(), &wk);
    defer qk.deinit();
    var qb = try QwenVision.initWith(a, tinyConfig(), &wb, false);
    defer qb.deinit();

    try std.testing.expectEqual(before, wk.count());
    try std.testing.expect(qk.blocks[0].qkv_q == null and qk.merger_fc1_q == null);
    try std.testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(qk.blocks[0].qkv_w));

    var px: [16 * 96]f32 = undefined;
    var prng = std.Random.DefaultPrng.init(5);
    for (&px) |*x| x.* = prng.random().float(f32) * 2 - 1;
    const patches = mlx.mlx_array_new_data(&px, &[_]c_int{ 16, 96 }, 2, .float32);
    defer _ = mlx.mlx_array_free(patches);
    const got = try qk.forward(patches, 4, 4);
    defer _ = mlx.mlx_array_free(got);
    const ref = try qb.forward(patches, 4, 4);
    defer _ = mlx.mlx_array_free(ref);
    const g = try common.gap(got, ref, qk.s);
    try std.testing.expectEqual(@as(f64, 0), g.max_abs);
}

fn qwenTowerKey(key: []const u8, _: void) bool {
    for (VISION_PREFIXES) |p| if (std.mem.startsWith(u8, key, p)) return true;
    return false;
}

test "qwen vision: the requantized tower stays within bf16's drift of the bf16 tower on house.jpeg at 640 tokens" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    const io = std.testing.io;
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const dir = try @import("../test_models.zig").packPath(&dir_buf, "Qwen3.8-Flash-Next-Sushi-4bpw");
    var config = model_parse.parseConfig(io, a, dir) catch return error.SkipZigTest;
    defer config.deinit(a);
    if (!config.qwen_vision) return error.SkipZigTest;
    const house = try common.loadHouse(a, io);
    defer a.free(house.rgb);

    // The picture stretched to a 40 x 64 patch grid: 2,560 patches, 640 merged tokens.
    const rh: u32 = 40 * config.qv_patch;
    const rw: u32 = 64 * config.qv_patch;
    const chw = try a.alloc(f32, 3 * @as(usize, rh) * rw);
    defer a.free(chw);
    try common.resizeRgbNormalizedChw(a, chw, house.rgb, house.h, house.w, rh, rw, .bicubic);
    const n: usize = 40 * 64;
    const feat: usize = 3 * @as(usize, config.qv_temporal_patch) * config.qv_patch * config.qv_patch;
    const pv = try a.alloc(f32, n * feat);
    defer a.free(pv);
    common.buildPixelValues(pv, chw, 3, rh, rw, config.qv_patch, config.qv_temporal_patch, config.qv_merge);
    const patches = mlx.mlx_array_new_data(pv.ptr, &[_]c_int{ @intCast(n), @intCast(feat) }, 2, .float32);
    defer _ = mlx.mlx_array_free(patches);

    const source = @import("../weights_where.zig");
    var wb = try source.loadWhere("qwen", io, a, dir, {}, qwenTowerKey);
    defer wb.deinit();
    var wq = try source.loadWhere("qwen", io, a, dir, {}, qwenTowerKey);
    defer wq.deinit();
    var qq = try QwenVision.init(a, config, &wq);
    defer qq.deinit();
    var qb = try QwenVision.initWith(a, config, &wb, false);
    defer qb.deinit();

    const got = try qq.forward(patches, 40, 64);
    defer _ = mlx.mlx_array_free(got);
    const ref = try qb.forward(patches, 40, 64);
    defer _ = mlx.mlx_array_free(ref);
    const g = try common.gap(got, ref, qq.s);
    try std.testing.expect(g.cos > 0.998);
}

test "qwen vision: on Sushi Cooler the tower, requantized and bf16, asks nothing of MLX" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    for ([_]bool{ true, false }) |quantize| {
        var we = try tinyTower();
        defer we.deinit();
        var cfg = tinyConfig();
        cfg.model_type = "qwen4_exp";
        cfg.expert_layout = .trellis_k4;
        cfg.expert_quant_codebook = .spec1;
        var on_engine = try QwenVision.initWith(a, cfg, &we, quantize);
        defer on_engine.deinit();
        try std.testing.expect(on_engine.ownStream() != null);
        for ([_][2]u32{ .{ 4, 4 }, .{ 8, 6 } }) |grid| {
            const n: usize = @as(usize, grid[0]) * grid[1];
            const px = try a.alloc(f32, n * 96);
            defer a.free(px);
            var prng = std.Random.DefaultPrng.init(grid[0]);
            for (px) |*x| x.* = prng.random().float(f32) * 2 - 1;
            const patches = mlx.mlx_array_new_data(px.ptr, &[_]c_int{ @intCast(n), 96 }, 2, .float32);
            defer _ = mlx.mlx_array_free(patches);
            const got = try on_engine.forward(patches, grid[0], grid[1]);
            defer _ = mlx.mlx_array_free(got);
            try mlx.check(mlx.mlx_array_eval(got));
        }
    }
}

test "qwen vision: an encode on the engine, image or video, refused at a checked call or a pool buffer fails, frees each array once and leaves the pool as it was" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    defer mlx.fault.disarm();
    defer mlx.engine.fault.disarm();
    const H = struct {
        t: *QwenVision,
        p: mlx.mlx_array,
        gt: u32,
        noinline fn run(h: *const @This()) !mlx.mlx_array {
            const out = if (h.gt > 1) h.t.forwardVideo(h.p, h.gt, 4, 4) else h.t.forward(h.p, 4, 4);
            std.mem.doNotOptimizeAway(h.gt);
            return out;
        }
        // One non-inlined entry shared by both `sweepSites` recording and `armAt` replay so shallow
        // pool asks inside `forward` hash the exact same 4-frame leaf stack under ReleaseFast.
        noinline fn invoke(h: @This()) !mlx.mlx_array {
            const out = h.run();
            std.mem.doNotOptimizeAway(h.p.ctx);
            return out;
        }
        fn inUse() u64 {
            mlx.engine.close();
            const st = mlx.engine.stats();
            return st.pool_bytes - st.pool_free;
        }
        fn bytesOf(x: mlx.mlx_array) ![]u8 {
            defer _ = mlx.mlx_array_free(x);
            try mlx.check(mlx.mlx_array_eval(x));
            const n = mlx.mlx_array_size(x) * mlx.mlx_array_itemsize(x);
            return std.testing.allocator.dupe(u8, mlx.mlx_array_data_uint8(x).?[0..n]);
        }
    };
    var w = try tinyTowerOnEngine();
    defer w.deinit();
    var cfg = tinyConfig();
    cfg.model_type = "qwen4_exp";
    cfg.expert_layout = .trellis_k4;
    cfg.expert_quant_codebook = .spec1;
    var tower = try QwenVision.initWith(a, cfg, &w, true);
    defer tower.deinit();
    defer mlx.engine.fault.sites = .{};
    // A site the image's encode refused is not refused again in the video's: the same code, the same cleanup.
    var refused: [2]std.AutoHashMapUnmanaged(u64, void) = .{ .empty, .empty };
    defer for (&refused) |*set| set.deinit(a);
    for ([_]u32{ 1, 2 }) |gt| {
        const px = try a.alloc(f32, 16 * gt * 96);
        defer a.free(px);
        var prng = std.Random.DefaultPrng.init(gt);
        for (px) |*x| x.* = prng.random().float(f32) * 2 - 1;
        const p = blk: {
            const scope = mlx.engine.enter(mlx.engine.stream());
            defer scope.end();
            break :blk try mlx.newData(px.ptr, &[_]c_int{ @intCast(16 * gt), 96 }, .float32);
        };
        defer _ = mlx.mlx_array_free(p);
        const h: H = .{ .t = &tower, .p = p, .gt = gt };
        const want = try H.bytesOf(try h.run());
        defer a.free(want);
        for ([_]bool{ false, true }) |pool| {
            // One clean encode records the site of every checked call, or pool buffer; each site is refused at its
            // first call, the pool's as the site's first ask.
            const G = struct {
                // The encode alone, as the sweep arms it.
                fn go(hh: H) anyerror!void {
                    _ = mlx.mlx_array_free(try hh.invoke());
                }
            };
            var points: std.ArrayList(mlx.FaultSites.SitePoint) = .empty;
            defer points.deinit(a);
            if (pool) {
                mlx.engine.fault.sites.lasts = false;
                const asks = try mlx.sweepSites(a, &mlx.engine.fault.sites, h, G.go);
                defer a.free(asks);
                try points.appendSlice(a, asks);
            } else {
                var list: std.ArrayList(u64) = .empty;
                defer list.deinit(a);
                mlx.fault.sitesPtr().* = .{ .list = &list, .gpa = a };
                const recorded = G.go(h);
                const unrecorded = mlx.fault.sitesPtr().failed;
                mlx.fault.sitesPtr().* = .{};
                try recorded;
                if (unrecorded) return error.OutOfMemory;
                // A checked call's point is its call number; the set below keeps each site's first.
                for (list.items, 1..) |site, n| try points.append(a, .{ .site = site, .n = n });
            }
            for (points.items) |pt| {
                if (try refused[@intFromBool(pool)].fetchPut(a, pt.site, {}) != null) continue;
                const base = H.inUse();
                const doubles = core.doubleReleases();
                if (pool) mlx.engine.fault.armAt(pt) else mlx.fault.arm(pt.n);
                const r = h.invoke();
                const fired = if (pool) !mlx.engine.fault.armed() else mlx.fault.didFire();
                mlx.fault.disarm();
                mlx.engine.fault.disarm();
                if (pool and !fired and !pt.strict) {
                    if (r) |o| _ = mlx.mlx_array_free(o) else |_| {}
                    continue;
                }
                if (!fired or (if (r) |_| true else |_| false)) {
                    std.debug.print("qwen vision: an encode of {d} groups armed at {s} {d}: {s}\n", .{ gt, if (pool) "pool buffer" else "checked call", pt.n, if (!fired) "never reached it" else "succeeded" });
                    if (r) |o| _ = mlx.mlx_array_free(o) else |_| {}
                    return error.TestUnexpectedResult;
                }
                if (r) |o| {
                    _ = mlx.mlx_array_free(o);
                } else |_| {
                    var said: [300]u8 = undefined;
                    _ = mlx.takeError(&said);
                }
                try std.testing.expectEqual(doubles, core.doubleReleases());
                try std.testing.expectEqual(base, H.inUse());
                const again = try H.bytesOf(try h.run());
                defer a.free(again);
                try std.testing.expectEqualSlices(u8, want, again);
            }
        }
    }
}

test "qwen vision: a tower load on the engine refused at a checked call or a pool buffer, or missing a tensor, leaves the pool as it was" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    defer mlx.fault.disarm();
    defer mlx.engine.fault.disarm();
    const inUse = struct {
        fn f() u64 {
            mlx.engine.close();
            const st = mlx.engine.stats();
            return st.pool_bytes - st.pool_free;
        }
    }.f;
    var cfg = tinyConfig();
    cfg.model_type = "qwen4_exp";
    cfg.expert_layout = .trellis_k4;
    cfg.expert_quant_codebook = .spec1;
    for ([_]bool{ false, true }) |pool| {
        // One clean load records the site of every checked call, or pool ask; each site is refused at its first.
        var points: std.ArrayList(u64) = .empty;
        defer points.deinit(a);
        {
            const rec = if (pool) &mlx.engine.fault.sites else mlx.fault.sitesPtr();
            var list: std.ArrayList(u64) = .empty;
            defer list.deinit(a);
            var w = try tinyTowerOnEngine();
            defer w.deinit();
            rec.* = .{ .list = &list, .gpa = a };
            const recorded = QwenVision.initWith(a, cfg, &w, true);
            const unrecorded = rec.failed;
            rec.* = .{};
            var t = try recorded;
            t.deinit();
            if (unrecorded) return error.OutOfMemory;
            var seen: std.AutoHashMapUnmanaged(u64, void) = .empty;
            defer seen.deinit(a);
            for (list.items, 1..) |site, n| {
                if (try seen.fetchPut(a, site, {}) == null) try points.append(a, n);
            }
        }
        // The weights' own bytes come and go with them: what a load leaves is what outlives them.
        for (points.items) |k| {
            const base = inUse();
            {
                var w = try tinyTowerOnEngine();
                defer w.deinit();
                if (pool) mlx.engine.fault.arm(k) else mlx.fault.arm(k);
                const r = QwenVision.initWith(a, cfg, &w, true);
                mlx.fault.disarm();
                mlx.engine.fault.disarm();
                if (r) |t| {
                    var tt = t;
                    tt.deinit();
                } else |_| {
                    var said: [300]u8 = undefined;
                    _ = mlx.takeError(&said);
                }
            }
            try std.testing.expectEqual(base, inUse());
        }
    }
    // A pack missing a tower tensor declines the tower: the load keeps nothing.
    const base = inUse();
    {
        var w = try tinyTowerOnEngine();
        defer w.deinit();
        _ = mlx.mlx_array_free(w.take("vision_tower.patch_embed.proj.bias").?);
        try expectError(error.MissingVisionWeights, QwenVision.initWith(a, cfg, &w, true));
    }
    try std.testing.expectEqual(base, inUse());
}

test "qwen vision: on the engine an encode's bill is what the pool keeps for it at the served widths, and the margin" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    const cfg = servedTowerConfig(2, 1152, 16, 4304, 2560, 2304);
    var w = try servedTower(cfg);
    defer w.deinit();
    var tower = try QwenVision.init(a, cfg, &w);
    defer tower.deinit();
    // The MLP's peak (14x14, 16x16), one chunk's sheets (32x32), whole chunks and a short last one (40x48).
    for ([_][2]u32{ .{ 14, 14 }, .{ 16, 16 }, .{ 32, 32 }, .{ 40, 48 } }) |grid| {
        const n: usize = @as(usize, grid[0]) * grid[1];
        const patches = try servedPatches(n, grid[0]);
        defer _ = mlx.mlx_array_free(patches);
        try mlx.check(mlx.mlx_array_eval(patches));
        mlx.engine.trim();
        const in_use = mlx.engine.poolTotal() - mlx.engine.poolFree();
        mlx.engine.resetPoolPeak(.process);
        const out = try tower.forward(patches, grid[0], grid[1]);
        defer _ = mlx.mlx_array_free(out);
        try mlx.check(mlx.mlx_array_eval(out));
        const held = EngineHeld.of(Widths.of(&cfg), ATTN_QUERY_ROWS, n);
        try std.testing.expectEqual(@max(held.attention, held.mlp), mlx.engine.poolPeak(.process) - in_use);
        try std.testing.expectEqual(held.kept() + @import("../billing/policy.zig").BILL_MARGIN_BYTES, encodeScratchBytes(&cfg, n));
        // The next encode under the bill finds every buffer it takes in the pool.
        const evictions = mlx.engine.stats().pool_evictions;
        const again = try tower.forward(patches, grid[0], grid[1]);
        defer _ = mlx.mlx_array_free(again);
        try mlx.check(mlx.mlx_array_eval(again));
        try std.testing.expectEqual(evictions, mlx.engine.stats().pool_evictions);
    }
}

test "qwen vision: a channels-last patch embedding is held once, flattened, and still gives the channels-first tower's bytes" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    var wf = try tinyTower();
    defer wf.deinit();
    var wl = try tinyTower();
    defer wl.deinit();
    {
        // The same weight stored channels-last, [out, kT, ps, ps, C], as mlx_lm writes a Conv3d.
        const first = wl.take("vision_tower.patch_embed.proj.weight").?;
        defer _ = mlx.mlx_array_free(first);
        var last = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(last);
        try mlx.check(mlx.mlx_transpose_axes(&last, first, &[_]c_int{ 0, 2, 3, 4, 1 }, 5, mlx.gpuStream()));
        var copy = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_contiguous(&copy, last, false, mlx.gpuStream()));
        try mlx.check(mlx.mlx_array_eval(copy));
        try wl.map.put(try a.dupe(u8, "vision_tower.patch_embed.proj.weight"), copy);
    }
    var tf = try QwenVision.init(a, tinyConfig(), &wf);
    defer tf.deinit();
    var tl = try QwenVision.init(a, tinyConfig(), &wl);
    defer tl.deinit();
    try std.testing.expect(wl.get("vision_tower.patch_embed.proj.weight") == null);
    const px = try a.alloc(f32, 16 * 96);
    defer a.free(px);
    var prng = std.Random.DefaultPrng.init(3);
    for (px) |*x| x.* = prng.random().float(f32) * 2 - 1;
    const p = try mlx.newData(px.ptr, &[_]c_int{ 16, 96 }, .float32);
    defer _ = mlx.mlx_array_free(p);
    const of = try tf.forward(p, 4, 4);
    defer _ = mlx.mlx_array_free(of);
    const ol = try tl.forward(p, 4, 4);
    defer _ = mlx.mlx_array_free(ol);
    try mlx.check(mlx.mlx_array_eval(of));
    try mlx.check(mlx.mlx_array_eval(ol));
    const n = mlx.mlx_array_size(of) * mlx.mlx_array_itemsize(of);
    try std.testing.expectEqualSlices(u8, mlx.mlx_array_data_uint8(of).?[0..n], mlx.mlx_array_data_uint8(ol).?[0..n]);
}

/// The tower's attention before its queries went by chunks, whole [heads, N, N] sheets: the parity test's reference.
fn wholeSheetAttention(self: *QwenVision, normed: mlx.mlx_array, blk: QBlock, cos: mlx.mlx_array, sin: mlx.mlx_array, n: c_int) !mlx.mlx_array {
    const hd: c_int = @intCast(self.head_dim);
    const heads: c_int = self.headsC();
    const qkv = try self.denseLinear(normed, blk.qkv_w, blk.qkv_b, blk.qkv_q); // [N, 3*hidden]
    defer _ = mlx.mlx_array_free(qkv);
    // [N, 3, heads, hd]
    var r = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(r);
    const rshape = [_]c_int{ n, 3, heads, hd };
    try mlx.check(mlx.mlx_reshape(&r, qkv, &rshape, 4, self.s));

    const sl_strides = [_]c_int{ 1, 1, 1, 1 };
    var parts: [3]mlx.mlx_array = undefined;
    var made: usize = 0;
    defer for (parts[0..made]) |p| {
        _ = mlx.mlx_array_free(p);
    };
    inline for (0..3) |j| {
        const start = [_]c_int{ 0, @intCast(j), 0, 0 };
        const stop = [_]c_int{ n, @intCast(j + 1), heads, hd };
        var sliced = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(sliced);
        try mlx.check(mlx.mlx_slice(&sliced, r, &start, 4, &stop, 4, &sl_strides, 4, self.s));
        const flat = [_]c_int{ n, heads, hd };
        parts[j] = mlx.mlx_array_new(); // [N, heads, hd]
        made += 1;
        try mlx.check(mlx.mlx_reshape(&parts[j], sliced, &flat, 3, self.s));
    }

    const q_rope = try self.applyVisionRope(parts[0], cos, sin, n, hd);
    defer _ = mlx.mlx_array_free(q_rope);
    const k_rope = try self.applyVisionRope(parts[1], cos, sin, n, hd);
    defer _ = mlx.mlx_array_free(k_rope);

    // [N, heads, hd] → [heads, N, hd], in fp32 to mirror the reference's
    // fused SDPA (bf16 in/out, fp32 internal accumulation). Computing the
    // score/softmax/context core in bf16 leaves sparse ~0.9 outliers on
    // high-variance channels; fp32 internals match the reference far closer.
    const perm = [_]c_int{ 1, 0, 2 };
    var qh = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(qh);
    try mlx.check(mlx.mlx_transpose_axes(&qh, q_rope, &perm, 3, self.s));
    try mlx.check(mlx.mlx_astype(&qh, qh, .float32, self.s));
    var kh = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kh);
    try mlx.check(mlx.mlx_transpose_axes(&kh, k_rope, &perm, 3, self.s));
    try mlx.check(mlx.mlx_astype(&kh, kh, .float32, self.s));
    var vh = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(vh);
    try mlx.check(mlx.mlx_transpose_axes(&vh, parts[2], &perm, 3, self.s));
    try mlx.check(mlx.mlx_astype(&vh, vh, .float32, self.s));

    // scores = q @ k^T * scale
    const kperm = [_]c_int{ 0, 2, 1 };
    var kt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(kt);
    try mlx.check(mlx.mlx_transpose_axes(&kt, kh, &kperm, 3, self.s));
    // Each [heads, N, N] f32 sheet goes as soon as the next is made. The engine runs every op as it is built and
    // reuses a buffer only once its pass has run, so there each step is evaluated: two sheets at a time, not four.
    var sheets: [3]mlx.mlx_array = .{ mlx.mlx_array_new(), mlx.mlx_array_new(), mlx.mlx_array_new() };
    defer for (sheets) |sh| {
        if (sh.ctx != null) _ = mlx.mlx_array_free(sh);
    };
    try mlx.check(mlx.mlx_matmul(&sheets[0], qh, kt, self.s)); // scores
    if (self.own) try mlx.check(mlx.mlx_array_eval(sheets[0]));
    const scale = try mlx.newFloat(1.0 / @sqrt(@as(f32, @floatFromInt(self.head_dim))));
    defer _ = mlx.mlx_array_free(scale);
    try mlx.check(mlx.mlx_multiply(&sheets[1], sheets[0], scale, self.s)); // scaled
    dropWhole(&sheets[0]);
    if (self.own) try mlx.check(mlx.mlx_array_eval(sheets[1]));
    try mlx.check(mlx.mlx_softmax_axis(&sheets[2], sheets[1], -1, true, self.s)); // probs
    dropWhole(&sheets[1]);
    if (self.own) try mlx.check(mlx.mlx_array_eval(sheets[2]));
    var ctx32 = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ctx32);
    try mlx.check(mlx.mlx_matmul(&ctx32, sheets[2], vh, self.s)); // [heads, N, hd] f32
    dropWhole(&sheets[2]);
    var ctx = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ctx);
    try mlx.check(mlx.mlx_astype(&ctx, ctx32, .bfloat16, self.s));

    // [heads, N, hd] → [N, heads*hd]
    const operm = [_]c_int{ 1, 0, 2 };
    var ctt = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ctt);
    try mlx.check(mlx.mlx_transpose_axes(&ctt, ctx, &operm, 3, self.s));
    var flat = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(flat);
    const fshape = [_]c_int{ n, @intCast(self.hidden) };
    try mlx.check(mlx.mlx_reshape(&flat, ctt, &fshape, 2, self.s));
    return self.denseLinear(flat, blk.proj_w, blk.proj_b, blk.proj_q);
}

fn dropWhole(sheet: *mlx.mlx_array) void {
    _ = mlx.mlx_array_free(sheet.*);
    sheet.* = .{ .ctx = null };
}

test "qwen vision: attention by chunks of query rows gives the whole-sheet attention's bytes, and so the tower's, on the engine" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    {
        var w = try tinyTower();
        defer w.deinit();
        var cfg = tinyConfig();
        cfg.model_type = "qwen4_exp";
        cfg.expert_layout = .trellis_k4;
        cfg.expert_quant_codebook = .spec1;
        var tower = try QwenVision.init(a, cfg, &w);
        defer tower.deinit();
        // Three whole chunks; two and a ragged one.
        for ([_][2]u32{ .{ 8, 6 }, .{ 4, 10 } }) |grid| {
            const n: c_int = @intCast(grid[0] * grid[1]);
            const run = mlx.engine.makers(true);
            defer run.end();
            const patches = try servedPatches(@intCast(n), grid[1]);
            defer _ = mlx.mlx_array_free(patches);
            const rope = try tower.buildVisionRope(grid[0], grid[1]);
            defer _ = mlx.mlx_array_free(rope.cos);
            defer _ = mlx.mlx_array_free(rope.sin);
            var half = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(half);
            try mlx.check(mlx.mlx_astype(&half, patches, .bfloat16, tower.s));
            const normed = try tower.denseLinear(half, tower.patch_w, tower.patch_b, null);
            defer _ = mlx.mlx_array_free(normed);
            const want = try wholeSheetAttention(&tower, normed, tower.blocks[0], rope.cos, rope.sin, n);
            defer _ = mlx.mlx_array_free(want);
            tower.attn_rows = 16;
            const got = try tower.attention(normed, tower.blocks[0], rope.cos, rope.sin, n);
            defer _ = mlx.mlx_array_free(got);
            try expectSameBytes(want, got);
            const by_chunks = try tower.forward(patches, grid[0], grid[1]);
            defer _ = mlx.mlx_array_free(by_chunks);
            tower.attn_rows = ATTN_QUERY_ROWS;
            const whole = try tower.forward(patches, grid[0], grid[1]);
            defer _ = mlx.mlx_array_free(whole);
            try expectSameBytes(whole, by_chunks);
        }
    }
}

fn expectSameBytes(want: mlx.mlx_array, got: mlx.mlx_array) !void {
    try mlx.check(mlx.mlx_array_eval(want));
    try mlx.check(mlx.mlx_array_eval(got));
    try std.testing.expectEqualSlices(c_int, mlx.getShape(want), mlx.getShape(got));
    const bytes = mlx.mlx_array_size(want) * mlx.mlx_array_itemsize(want);
    try std.testing.expectEqualSlices(u8, mlx.mlx_array_data_uint8(want).?[0..bytes], mlx.mlx_array_data_uint8(got).?[0..bytes]);
}

test "a Qwen encode on the engine admitted at its bill, with a request's rest of free buffers in the pool, holds no more than in use and the bill" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    const cfg = servedTowerConfig(2, 1152, 16, 4304, 2560, 2304);
    var w = try servedTower(cfg);
    defer w.deinit();
    var tower = try QwenVision.init(a, cfg, &w);
    defer tower.deinit();
    const s = tower.ownStream().?;
    for ([_][2]u32{ .{ 32, 32 }, .{ 64, 64 } }) |grid| {
        for ([_]u64{ 0, 12 }) |rest_n| {
            mlx.engine.close();
            mlx.engine.trim();
            // A request's end leaves free buffers in the pool, up to its rest cap; the encode's check reads them as free.
            {
                const zeros = try a.alloc(u8, 48 << 20);
                defer a.free(zeros);
                @memset(zeros, 0);
                var held: [12]mlx.mlx_array = undefined;
                for (0..rest_n) |i| {
                    mlx.engine.room(&.{zeros.len});
                    const scope = mlx.engine.enter(s);
                    defer scope.end();
                    held[i] = try mlx.newData(zeros.ptr, &[_]c_int{@intCast(zeros.len)}, .uint8);
                }
                for (held[0..rest_n]) |x| _ = mlx.mlx_array_free(x);
                mlx.engine.close();
            }
            const st0 = mlx.engine.stats();
            const in_use = st0.pool_bytes - st0.pool_free;
            const n: usize = @as(usize, grid[0]) * grid[1];
            // visionEncodeBill on a served config: the tower's scratch, the patches and three copies of the rows out.
            const bill = encodeScratchBytes(&cfg, n) + n * 384 + 3 * (n / 4) * cfg.qv_out_hidden * 2;
            mlx.engine.resetPoolPeak(.process);
            // As a pool-billed encode runs: under its bill from before its first array.
            try mlx.engine.budget(bill);
            defer mlx.engine.budget(std.math.maxInt(u64)) catch {};
            const patches = blk: {
                const scope = mlx.engine.enter(s);
                defer scope.end();
                break :blk try servedPatches(n, grid[0]);
            };
            defer _ = mlx.mlx_array_free(patches);
            try mlx.check(mlx.mlx_array_eval(patches));
            const out = try tower.forwardWithBilling(patches, grid[0], grid[1], .caller_billed);
            defer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_array_eval(out));
            mlx.engine.close();
            const peak = mlx.engine.poolHeldPeak(.process);
            // The pool held its rest before the encode began; the encode may not grow it past that or past its bill.
            errdefer std.debug.print("{d}x{d}, {d} MB of rest free: {d} MB in use, a {d} MB bill, {d} MB held at the peak\n", .{ grid[0], grid[1], st0.pool_free >> 20, in_use >> 20, bill >> 20, peak >> 20 });
            try std.testing.expect(peak <= @max(in_use + bill, st0.pool_bytes));
        }
    }
}

test "QwenVision.fillVisionRopeHost matches scalar bit-for-bit across empty, sub-vector, exact, and odd-tail dims" {
    const a = std.testing.allocator;
    const scalar = struct {
        fn run(allocator: std.mem.Allocator, gh: u32, gw: u32, hd: usize, merge: u32, theta: f64, cos_buf: []f32, sin_buf: []f32) !void {
            const half = hd / 2;
            const nfreq = half / 2;
            const mh = gh / merge;
            const mw = gw / merge;
            const inv_freq = try allocator.alloc(f64, nfreq);
            defer allocator.free(inv_freq);
            for (0..nfreq) |k| {
                const exp = -@as(f64, @floatFromInt(2 * k)) / @as(f64, @floatFromInt(half));
                inv_freq[k] = std.math.pow(f64, theta, exp);
            }
            var token: usize = 0;
            for (0..mh) |bh| for (0..mw) |bw| for (0..merge) |ir| for (0..merge) |ic| {
                const row: f64 = @floatFromInt(bh * merge + ir);
                const col: f64 = @floatFromInt(bw * merge + ic);
                const o = token * hd;
                for (0..nfreq) |k| {
                    const ah = row * inv_freq[k];
                    const aw = col * inv_freq[k];
                    cos_buf[o + k] = @floatCast(@cos(ah));
                    cos_buf[o + nfreq + k] = @floatCast(@cos(aw));
                    cos_buf[o + half + k] = @floatCast(@cos(ah));
                    cos_buf[o + half + nfreq + k] = @floatCast(@cos(aw));
                    sin_buf[o + k] = @floatCast(@sin(ah));
                    sin_buf[o + nfreq + k] = @floatCast(@sin(aw));
                    sin_buf[o + half + k] = @floatCast(@sin(ah));
                    sin_buf[o + half + nfreq + k] = @floatCast(@sin(aw));
                }
                token += 1;
            };
        }
    }.run;

    const Case = struct { gh: u32, gw: u32, hd: usize, merge: u32 };
    const cases = [_]Case{
        .{ .gh = 0, .gw = 4, .hd = 64, .merge = 2 },
        .{ .gh = 4, .gw = 6, .hd = 12, .merge = 2 }, // nfreq = 3 (sub-vector)
        .{ .gh = 4, .gw = 6, .hd = 32, .merge = 2 }, // nfreq = 8 (exact)
        .{ .gh = 6, .gw = 8, .hd = 44, .merge = 2 }, // nfreq = 11 (8 + 3 tail)
        .{ .gh = 8, .gw = 12, .hd = 64, .merge = 2 }, // nfreq = 16 (production)
    };
    for (cases) |c| {
        const n = @as(usize, c.gh) * c.gw * c.hd;
        const want_c = try a.alloc(f32, n);
        defer a.free(want_c);
        const want_s = try a.alloc(f32, n);
        defer a.free(want_s);
        const got_c = try a.alloc(f32, n);
        defer a.free(got_c);
        const got_s = try a.alloc(f32, n);
        defer a.free(got_s);
        try scalar(a, c.gh, c.gw, c.hd, c.merge, 10000.0, want_c, want_s);
        try QwenVision.fillVisionRopeHost(a, c.gh, c.gw, c.hd, c.merge, 10000.0, got_c, got_s);
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want_c), std.mem.sliceAsBytes(got_c));
        try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want_s), std.mem.sliceAsBytes(got_s));
    }
}

test "qwen vision: dynamic attach/encode/detach 3x loop (affine-8 & bf16) is zero-leak, bit-exact with resident, and compiles 0 late PSOs" {
    try mlx.requireGpu();
    const a = std.testing.allocator;
    const io = std.testing.io;
    const cooler_pipelines = @import("../arch/cooler_pipelines.zig");
    const metal = @import("../metal.zig");
    const prev_bf16 = common.shared().vision_bf16;
    defer common.shared().vision_bf16 = prev_bf16;
    defer mlx.engine.seal(false);
    defer mlx.engine.budget(1 << 62) catch {};

    var cfg = servedTowerConfig(2, 128, 4, 256, 128, 16);
    cfg.qwen_vision = true;
    cfg.has_vision = true;
    cfg.vision_dynamic = true;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();

    // Write a compact Qwen3-VL safetensors shard (`model.visual.*`, channels_first Conv3d).
    const h: u64 = cfg.qv_hidden;
    const inter: u64 = cfg.qv_intermediate;
    const m: u64 = h * 4;
    const out_d: u64 = cfg.qv_out_hidden;
    var name_arena = std.heap.ArenaAllocator.init(a);
    defer name_arena.deinit();
    const na = name_arena.allocator();
    const TSpec = struct { name: []const u8, shape: []const u64 };
    var specs: std.ArrayList(TSpec) = .empty;
    defer specs.deinit(a);
    try specs.appendSlice(a, &.{
        .{ .name = "model.visual.patch_embed.proj.weight", .shape = &.{ h, 3, cfg.qv_temporal_patch, cfg.qv_patch, cfg.qv_patch } },
        .{ .name = "model.visual.patch_embed.proj.bias", .shape = &.{h} },
        .{ .name = "model.visual.pos_embed.weight", .shape = &.{ cfg.qv_num_pos_emb, h } },
        .{ .name = "model.visual.merger.norm.weight", .shape = &.{h} },
        .{ .name = "model.visual.merger.norm.bias", .shape = &.{h} },
        .{ .name = "model.visual.merger.linear_fc1.weight", .shape = &.{ m, m } },
        .{ .name = "model.visual.merger.linear_fc1.bias", .shape = &.{m} },
        .{ .name = "model.visual.merger.linear_fc2.weight", .shape = &.{ out_d, m } },
        .{ .name = "model.visual.merger.linear_fc2.bias", .shape = &.{out_d} },
    });
    for (0..cfg.qv_depth) |i| {
        try specs.appendSlice(a, &.{
            .{ .name = try std.fmt.allocPrint(na, "model.visual.blocks.{d}.norm1.weight", .{i}), .shape = &.{h} },
            .{ .name = try std.fmt.allocPrint(na, "model.visual.blocks.{d}.norm1.bias", .{i}), .shape = &.{h} },
            .{ .name = try std.fmt.allocPrint(na, "model.visual.blocks.{d}.norm2.weight", .{i}), .shape = &.{h} },
            .{ .name = try std.fmt.allocPrint(na, "model.visual.blocks.{d}.norm2.bias", .{i}), .shape = &.{h} },
            .{ .name = try std.fmt.allocPrint(na, "model.visual.blocks.{d}.attn.qkv.weight", .{i}), .shape = &.{ 3 * h, h } },
            .{ .name = try std.fmt.allocPrint(na, "model.visual.blocks.{d}.attn.qkv.bias", .{i}), .shape = &.{3 * h} },
            .{ .name = try std.fmt.allocPrint(na, "model.visual.blocks.{d}.attn.proj.weight", .{i}), .shape = &.{ h, h } },
            .{ .name = try std.fmt.allocPrint(na, "model.visual.blocks.{d}.attn.proj.bias", .{i}), .shape = &.{h} },
            .{ .name = try std.fmt.allocPrint(na, "model.visual.blocks.{d}.mlp.linear_fc1.weight", .{i}), .shape = &.{ inter, h } },
            .{ .name = try std.fmt.allocPrint(na, "model.visual.blocks.{d}.mlp.linear_fc1.bias", .{i}), .shape = &.{inter} },
            .{ .name = try std.fmt.allocPrint(na, "model.visual.blocks.{d}.mlp.linear_fc2.weight", .{i}), .shape = &.{ h, inter } },
            .{ .name = try std.fmt.allocPrint(na, "model.visual.blocks.{d}.mlp.linear_fc2.bias", .{i}), .shape = &.{h} },
        });
    }

    var hdr: std.ArrayList(u8) = .empty;
    defer hdr.deinit(a);
    var payload: std.ArrayList(u8) = .empty;
    defer payload.deinit(a);
    try hdr.append(a, '{');
    for (specs.items, 0..) |sp, idx| {
        if (idx > 0) try hdr.append(a, ',');
        var elems: usize = 1;
        for (sp.shape) |dv| elems *= @intCast(dv);
        const start = payload.items.len;
        const is_norm_w = std.mem.indexOf(u8, sp.name, "norm") != null and std.mem.endsWith(u8, sp.name, ".weight");
        for (0..elems) |ei| {
            const f: f32 = if (is_norm_w) 1.0 else @as(f32, @floatFromInt(@as(i32, @intCast((ei + idx * 7) % 11)) - 5)) * 0.02;
            const b: u16 = @truncate(@as(u32, @bitCast(f)) >> 16);
            try payload.appendSlice(a, std.mem.asBytes(&b));
        }
        const end = payload.items.len;
        try hdr.appendSlice(a, try std.fmt.allocPrint(na, "\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[", .{sp.name}));
        for (sp.shape, 0..) |dv, di| {
            if (di > 0) try hdr.append(a, ',');
            try hdr.appendSlice(a, try std.fmt.allocPrint(na, "{d}", .{dv}));
        }
        try hdr.appendSlice(a, try std.fmt.allocPrint(na, "],\"data_offsets\":[{d},{d}]}}", .{ start, end }));
    }
    try hdr.append(a, '}');
    const shard = try a.alloc(u8, 8 + hdr.items.len + payload.items.len);
    defer a.free(shard);
    std.mem.writeInt(u64, shard[0..8], hdr.items.len, .little);
    @memcpy(shard[8..][0..hdr.items.len], hdr.items);
    @memcpy(shard[8 + hdr.items.len ..], payload.items);
    try tmp.dir.writeFile(io, .{ .sub_path = "model-00001-of-00001.safetensors", .data = shard });

    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const model_dir = dir_buf[0..try tmp.dir.realPath(io, &dir_buf)];

    const grid_h: u32 = 4;
    const grid_w: u32 = 4;
    const n_patches: usize = @as(usize, grid_h) * grid_w;
    const feat: usize = 3 * cfg.qv_temporal_patch * cfg.qv_patch * cfg.qv_patch;
    const patch_f32 = try a.alloc(f32, n_patches * feat);
    defer a.free(patch_f32);
    for (patch_f32, 0..) |*p, i| p.* = @as(f32, @floatFromInt(@as(i32, @intCast(i % 15)) - 7)) * 0.05;

    for ([_]bool{ false, true }) |vision_bf16| {
        common.shared().vision_bf16 = vision_bf16;
        cooler_pipelines.clearWarmedVisionKeysForTest();
        defer cooler_pipelines.clearWarmedVisionKeysForTest();

        // 1. Cold dry PSO warmup (includes dummy requantize g=128/64 & transpose) before seal.
        mlx.engine.seal(false);
        {
            var dry = try QwenVision.initDry(a, cfg);
            defer dry.deinit();
            try dry.warmEngineDry();
        }

        // 2. Resident reference encode loaded from the exact same shard.
        const ref_bytes: []u8 = blk: {
            var res_w = try model_weights.loadWeightsWithVision(io, a, model_dir);
            defer res_w.deinit();
            var res_tower = try QwenVision.init(a, cfg, &res_w);
            defer res_tower.deinit();
            const scope = mlx.engine.enter(res_tower.s);
            defer scope.end();
            const p_arr = try mlx.newData(patch_f32.ptr, &.{ @intCast(n_patches), @intCast(feat) }, .float32);
            defer _ = mlx.mlx_array_free(p_arr);
            const out = try res_tower.forward(p_arr, grid_h, grid_w);
            defer _ = mlx.mlx_array_free(out);
            try mlx.check(mlx.mlx_array_eval(out));
            const raw = mlx.mlx_array_data_uint8(out).?;
            break :blk try a.dupe(u8, raw[0 .. mlx.mlx_array_size(out) * mlx.mlx_array_itemsize(out)]);
        };
        defer a.free(ref_bytes);

        mlx.engine.close();
        metal.commitResident();
        mlx.engine.trim();

        mlx.engine.seal(true);
        defer mlx.engine.seal(false);

        const regions0 = model_weights.ownedRegionCount();
        const owned0 = model_mod.shared().owned_bytes.load(.monotonic);
        const mapped0 = core.mappedTotal();
        const pool0 = core.poolTotal();
        const late0 = mlx.engine.latePipelines();

        // 3. 3x dynamic attach (with D97 pool closed `.refuse`!) -> encode -> bit-exact parity -> zero-leak detach -> 0 late PSOs!
        for (0..3) |_| {
            try core.closePool(.refuse);
            var dyn = QwenVision.attachDynamic(io, a, model_dir, cfg) catch |err| {
                core.closePool(.open) catch {};
                return err;
            };
            try core.closePool(.open);
            {
                const scope = mlx.engine.enter(dyn.s);
                defer scope.end();
                const p_arr = try mlx.newData(patch_f32.ptr, &.{ @intCast(n_patches), @intCast(feat) }, .float32);
                defer _ = mlx.mlx_array_free(p_arr);
                const out = try dyn.forward(p_arr, grid_h, grid_w);
                defer _ = mlx.mlx_array_free(out);
                try mlx.check(mlx.mlx_array_eval(out));
                const raw = mlx.mlx_array_data_uint8(out).?;
                try std.testing.expectEqualSlices(u8, ref_bytes, raw[0 .. mlx.mlx_array_size(out) * mlx.mlx_array_itemsize(out)]);
            }
            mlx.engine.close();
            dyn.deinit();
            metal.commitResident();
            mlx.engine.trim();

            try std.testing.expectEqual(regions0, model_weights.ownedRegionCount());
            try std.testing.expectEqual(owned0, model_mod.shared().owned_bytes.load(.monotonic));
            try std.testing.expectEqual(mapped0, core.mappedTotal());
            try std.testing.expectEqual(pool0, core.poolTotal());
            try std.testing.expectEqual(late0, mlx.engine.latePipelines());
        }
    }
}

test "qwen_vision: BillingMode controls pool self-capping without global state" {
    try std.testing.expect(BillingMode.self_billed.capsPool(true, false));
    try std.testing.expect(!BillingMode.self_billed.capsPool(true, true));
    try std.testing.expect(!BillingMode.self_billed.capsPool(false, false));
    try std.testing.expect(!BillingMode.caller_billed.capsPool(true, false));
    try std.testing.expect(!BillingMode.caller_billed.capsPool(true, true));
    try std.testing.expect(!BillingMode.caller_billed.capsPool(false, false));
    comptime {
        std.debug.assert(!@hasDecl(@This(), "encode_billed"));
        const Args = std.meta.ArgsTuple(@TypeOf(QwenVision.forwardWithBilling));
        std.debug.assert(@FieldType(Args, "4") == BillingMode);
    }
}
