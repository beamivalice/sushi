//! Step-5-Preview STQ trunk linears and pair-major routed MoE banks:
//! - Reads `trunk_quant` and `expert_quant` from `config.json` (refuses non-STQ codebooks and non-`pair_major` tile order).
//! - Wraps STQ trunk `Lin` banks (`embed_tokens`, `lm_head`, `self_attn.{q,k,v,o}_proj`, dense `mlp.{gate,up,down}_proj`,
//!   `share_expert.{gate,up,down}_proj`) via shared `trunk_stq` kernels.
//! - Loads routed MoE rate-group banks strictly from `.trellis_pm` (pack-order `.trellis` refused by name!) and runs
//!   post-SiLU clamped SwiGLU (`limit = 7`, `min(silu(g), limit) * clamp(u, -limit, limit)`) through
//!   `exl3.rate_groups.moeDecodePostSiluClamped` / `moePrefillEarlyTo` (`signedClampLimit(.post_silu, limit)`).
const std = @import("std");
const mlx = @import("../mlx.zig");
const log = @import("../log.zig");
const Ops = @import("../mlx_ops.zig").Ops;
const model_weights = @import("../model_weights.zig");
const exl3 = @import("sushi_exl3");
const trunk_stq = @import("../trunk_stq.zig");
const step5_config = @import("step5_config.zig");
const Arr = mlx.mlx_array;

/// What an STQ pack's `config.json` stamps: how its trunk banks and routed experts decode, and whether its codes are
/// synthetic (`--synthetic-codes`). A BF16 checkpoint has neither block.
pub const Quant = struct {
    trunk: ?exl3.format.Decode = null,
    expert: ?exl3.format.Decode = null,
    synthetic: bool = false,
};

/// Parses top-level `trunk_quant` / `expert_quant` blocks from `config.json`.
/// Refuses non-STQ codebooks and any `expert_tile_order` other than `"pair_major"` by name.
pub fn parseQuant(root: std.json.ObjectMap) !Quant {
    var q: Quant = .{};
    if (root.get("trunk_quant")) |b| q.trunk = try stqDecode(b);
    if (root.get("expert_quant")) |b| {
        if (b == .object) {
            if (b.object.get("tile_order")) |to| {
                if (to != .string or !std.mem.eql(u8, to.string, "pair_major")) {
                    log.err("step5_vl: expert_quant tile_order must be pair_major (pack-order refused)\n", .{});
                    return error.Step5PackOrderRefused;
                }
            }
        }
        q.expert = try stqDecode(b);
    }
    if (root.get("expert_tile_order")) |to| {
        if (to != .string or !std.mem.eql(u8, to.string, "pair_major")) {
            log.err("step5_vl: expert_tile_order must be pair_major (pack-order refused)\n", .{});
            return error.Step5PackOrderRefused;
        }
    }
    if (root.get("synthetic")) |v| q.synthetic = v == .bool and v.bool;
    return q;
}

pub fn parseQuantText(gpa: std.mem.Allocator, text: []const u8) !Quant {
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, text, .{});
    defer parsed.deinit();
    if (parsed.value != .object) return error.UnsupportedStep5Config;
    return parseQuant(parsed.value.object);
}

pub fn readQuant(io: std.Io, gpa: std.mem.Allocator, dir: []const u8) !Quant {
    var d = try std.Io.Dir.openDirAbsolute(io, dir, .{});
    defer d.close(io);
    const text = try d.readFileAlloc(io, "config.json", gpa, .limited(1 << 20));
    defer gpa.free(text);
    return parseQuantText(gpa, text);
}

fn stqDecode(block: std.json.Value) !exl3.format.Decode {
    const spec = try exl3.parseQuantBlock(block);
    if (!spec.codebook.hasTable()) {
        log.err("step5_vl: a quant block names {s}, not an STQ codebook\n", .{@tagName(spec.codebook)});
        return error.UnsupportedStep5Config;
    }
    return .{ .codebook = spec.codebook, .window = spec.window, .table = spec.table };
}

/// A one-bank trellis linear: `w` U16 `[1, in/16, out/16, n]`, `suh` F16 `[1, in]`, `svh` F16 `[1, out]`.
pub const Bank = struct {
    w: Arr,
    suh: Arr,
    svh: Arr,
    dec: exl3.format.Decode,

    pub fn inDim(self: Bank) c_int {
        return mlx.getShape(self.w)[1] * 16;
    }

    pub fn outDim(self: Bank) c_int {
        return mlx.getShape(self.w)[2] * 16;
    }
};

/// A trunk linear `[out, in]`: stored dense weight (BF16 in the release) or STQ trellis bank (`stq`).
pub const Lin = struct {
    w: Arr = .{ .ctx = null },
    stq: ?Bank = null,

    pub fn dense(w: Arr) Lin {
        return .{ .w = w };
    }
};

/// Cap on a trunk bank decoded to f16 for one wide forward (128 MiB of f16).
pub const decoded_max_weights: usize = 1 << 26;

fn wideRows(x: Arr) bool {
    return joinedWide(x);
}

fn joinedWide(x: Arr) bool {
    const sh = mlx.getShape(x);
    if (sh.len != 2) return false;
    const rows = sh[0];
    return rows > exl3.project_rows.PROJECT_ROWS_MAX and rows <= @import("step5_forward.zig").joinedRowsMax();
}

fn joinedRow32(x: Arr) bool {
    const sh = mlx.getShape(x);
    if (sh.len != 2) return false;
    const rows = sh[0];
    return rows > exl3.project_rows.ROWS_NAX_BF16_MAX and rows <= @import("step5_forward.zig").joinedRowsMax();
}

fn applyPreparedInner(o: *Ops, prepared: Arr, b: Bank) !Arr {
    const sh = mlx.getShape(prepared);
    const rows = sh[0];
    const in = sh[1];
    const out = b.outDim();
    const weights: usize = @as(usize, @intCast(in)) * @as(usize, @intCast(out));
    const exact_order = exl3.trunk_gemm.denseOrderMatches(rows, in, out);
    const use_decoded = exl3.trunk_gemm.decodedCanServe() and exl3.linear.force_arm == null and
        rows >= exl3.trunk_gemm.DECODED_MIN_ROWS and weights <= decoded_max_weights and
        (exact_order or mlx.engine.isStream(o.s));
    try b.dec.requireTable();
    exl3.kernels.setDecodeParams(b.dec);
    const inputs = try exl3.linear.gemmInputs(1, @intCast(rows), exl3.kernels.gemmWindowRows());
    if (use_decoded) {
        exl3.trunk_gemm.decoded_calls += 1;
        const w = try exl3.trunk_gemm.decodeDense(o.s, b.w);
        defer _ = mlx.mlx_array_free(w);
        var wt = mlx.mlx_array_new();
        defer _ = mlx.mlx_array_free(wt);
        try mlx.check(mlx.mlx_transpose(&wt, w, o.s));
        var mm = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(mm);
        if (exact_order) {
            try mlx.check(mlx.mlx_matmul(&mm, prepared, wt, o.s));
        } else {
            const arm_m: usize = @max(1025, @as(usize, @intCast(@divTrunc(in, 3))) + 1);
            try mlx.check(mlx.engine.matmulRowsAs(&mm, prepared, wt, arm_m));
        }
        return o.own(mm);
    }
    return o.own(try exl3.kernels.innerGemmSortedTable(o.s, prepared, b.w, inputs.slots, exl3.kernels.gemmWindowRows(), true, inputs.tab));
}

fn applyPreparedStored(o: *Ops, prepared: Arr, b: Bank) !Arr {
    const inner = try applyPreparedInner(o, prepared, b);
    const inputs = try exl3.linear.gemmInputs(1, @intCast(mlx.getShape(prepared)[0]), exl3.kernels.gemmWindowRows());
    return try o.own(try exl3.kernels.finishIndexedAs(o.s, inner, b.svh, inputs.slots, .bfloat16));
}

fn applyWideDecoded(o: *Ops, x: Arr, b: Bank) !?Arr {
    if (!exl3.trunk_gemm.decodedCanServe() or exl3.linear.force_arm != null) return null;
    const sh = mlx.getShape(x);
    if (sh.len != 2) return null;
    const rows = sh[0];
    const in = sh[1];
    if (rows < exl3.trunk_gemm.DECODED_MIN_ROWS or in != b.inDim()) return null;
    const out = b.outDim();
    const weights: usize = @as(usize, @intCast(in)) * @as(usize, @intCast(out));
    if (weights > decoded_max_weights) return null;
    const exact_order = exl3.trunk_gemm.denseOrderMatches(rows, in, out);
    if (weights <= exl3.trunk_gemm.DECODED_MAX_WEIGHTS and exact_order) return null;
    if (!exact_order and !mlx.engine.isStream(o.s)) return null;
    try b.dec.requireTable();
    exl3.kernels.setDecodeParams(b.dec);
    const xb = try o.cast(x, .bfloat16);
    const inputs = try exl3.linear.gemmInputs(1, @intCast(rows), exl3.kernels.gemmWindowRows());
    const prepared = try exl3.kernels.prepareIndexed(o.s, xb, b.suh, inputs.slots);
    defer _ = mlx.mlx_array_free(prepared);
    return try applyPreparedStored(o, prepared, b);
}

/// `x · Wᵀ` through the bank as f32.
pub fn apply(o: *Ops, x: Arr, b: Bank) !Arr {
    return applyWith(o, x, b, false);
}

/// `apply` with explicit `lm_head_nax` opt-in for `9..32`-row joined `lm_head` paths.
/// Routes `17..32`-row joined projections on NAX through precompiled `projectRowsI8` (`i8_row32 = true`)
/// while keeping `1..16` rows on exact BF16 NAX (`trunk_stq`) and `> 32` rows on decoded/sorted GEMM.
pub fn applyWith(o: *Ops, x: Arr, b: Bank, lm_head_nax: bool) !Arr {
    if (joinedRow32(x)) {
        // Preserve BF16 input rounding while letting `projectRowsI8` write FP32 output directly without BF16 output quantization.
        const xf = if (mlx.mlx_array_dtype(x) == .float32)
            try o.cast(try o.cast(x, .bfloat16), .float32)
        else
            try o.cast(x, .float32);
        return o.own(try exl3.linear.linearWith(
            o.s,
            xf,
            .{ .trellis = b.w, .suh = b.suh, .svh = b.svh },
            b.dec,
            .{ .rows = .{ .exact = true, .wide = true, .lm_head_nax = lm_head_nax, .i8_row32 = true }, .decoded_billed = true },
        ));
    }
    if (!joinedWide(x)) if (try applyWideDecoded(o, x, b)) |y| return o.cast(y, .float32);
    return o.own(try trunk_stq.matmulThruBf16With(o.s, x, b.w, b.suh, b.svh, b.dec, wideRows(x), lm_head_nax));
}

/// `apply` returning BF16 rows directly (`1..16` exact BF16 NAX, `17..32` `projectRowsI8`, `> 32` decoded/sorted GEMM).
pub fn applyStored(o: *Ops, x: Arr, b: Bank) !Arr {
    if (joinedRow32(x)) {
        const xb = try o.cast(x, .bfloat16);
        return o.own(try exl3.linear.linearWith(
            o.s,
            xb,
            .{ .trellis = b.w, .suh = b.suh, .svh = b.svh },
            b.dec,
            .{ .rows = .{ .exact = true, .wide = true, .i8_row32 = true }, .decoded_billed = true },
        ));
    }
    if (!joinedWide(x)) {
        if (try applyWideDecoded(o, x, b)) |y| return y;
        if (mlx.mlx_array_dtype(x) == .float32) return o.own(try trunk_stq.matmulThruBf16Stored(o.s, x, b.w, b.suh, b.svh, b.dec));
        return o.own(try trunk_stq.matmul(o.s, try o.cast(x, .bfloat16), b.w, b.suh, b.svh, b.dec, wideRows(x)));
    }
    return o.own(try trunk_stq.matmul(o.s, try o.cast(x, .bfloat16), b.w, b.suh, b.svh, b.dec, true));
}

/// Loads `<base>.{trellis,suh,svh}` as a trellis bank when present, else null.
pub fn load(w: *const model_weights.Weights, base: []const u8, dec: ?exl3.format.Decode, owned: *std.ArrayList(Arr), gpa: std.mem.Allocator, s: mlx.mlx_stream) !?Bank {
    const t = (try trunk_stq.load(w, base, dec, owned, gpa, s)) orelse return null;
    return .{ .w = t.w, .suh = t.s, .svh = t.b, .dec = dec.? };
}

/// Loads routed experts of MoE layer `l` (`model.layers.{l}.mlp.switch_mlp.{gate,up,down}_proj.g{G}.{trellis_pm,suh,svh}`),
/// strictly `pair_major`. Pack-order `.trellis` tensors are explicitly refused by name (`error.Step5PackOrderRefused`).
/// Returns null when the layer has no STQ rate-group tensors (a BF16 checkpoint).
pub fn loadExperts(w: *model_weights.Weights, l: usize, s: mlx.mlx_stream, gpa: std.mem.Allocator) !?exl3.Ragged {
    // Explicitly refuse pack-order `.trellis` routed expert tensors by name.
    for ([_][]const u8{ "gate", "up", "down" }) |proj| {
        var check_buf: [128]u8 = undefined;
        const pack_name = try std.fmt.bufPrint(&check_buf, "model.layers.{d}.mlp.switch_mlp.{s}_proj.g0.trellis", .{ l, proj });
        if (w.get(pack_name) != null) return error.Step5PackOrderRefused;
    }

    var banks: [exl3.group_layout.max_groups]exl3.Bank = undefined;
    var n: usize = 0;
    while (n < banks.len) : (n += 1) {
        var projs: [3]exl3.Proj = undefined;
        var found: usize = 0;
        for ([_][]const u8{ "gate", "up", "down" }, &projs) |proj, *p| {
            var parts: [3]Arr = undefined;
            for ([_][]const u8{ "trellis_pm", "suh", "svh" }, &parts) |leaf, *d| {
                var buf: [128]u8 = undefined;
                const name = try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.switch_mlp.{s}_proj.g{d}.{s}", .{ l, proj, n, leaf });
                if (w.get(name)) |a| {
                    d.* = a;
                    found += 1;
                }
            }
            p.* = .{ .trellis = parts[0], .suh = parts[1], .svh = parts[2] };
        }
        if (found == 0) break;
        if (found != 9) {
            log.err("step5_vl: layer {d}'s expert group g{d} lacks a bank or a scale\n", .{ l, n });
            return error.Step5ExpertLayout;
        }
        banks[n] = .{ .gate = projs[0], .up = projs[1], .down = projs[2] };
    }
    if (n == 0) return null;
    var rb = try @import("../owned_weights.zig").raggedOwned(s, banks[0..n], .pair_major, null);
    errdefer rb.deinit();
    if (rb.view_count != n) return rb;
    for (0..n) |g| for ([_][]const u8{ "gate", "up", "down" }, 0..) |proj, pi| for ([_][]const u8{ "trellis_pm", "suh", "svh" }, 0..) |leaf, li| {
        var buf: [128]u8 = undefined;
        const name = try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.switch_mlp.{s}_proj.g{d}.{s}", .{ l, proj, g, leaf });
        const entry = w.map.getPtr(name) orelse continue;
        const p = switch (pi) {
            0 => rb.views[g].gate,
            1 => rb.views[g].up,
            else => rb.views[g].down,
        };
        var view = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(view);
        try mlx.check(mlx.mlx_array_set(&view, switch (li) {
            0 => p.trellis,
            1 => p.suh,
            else => p.svh,
        }));
        _ = mlx.mlx_array_free(entry.*);
        entry.* = view;
    };
    _ = gpa;
    return rb;
}

/// Runs routed MoE over `x` `[T, hidden]` through the post-SiLU clamped trellis chain
/// (`min(silu(gate), limit) * clamp(up, -limit, limit)`), returning `[T, hidden]` FP32.
pub fn routed(s: mlx.mlx_stream, dec: exl3.format.Decode, limit: f32, rb: *const exl3.Ragged, x: Arr, picks: Arr, weights: Arr) !Arr {
    return routedAs(s, dec, limit, rb, x, picks, weights, .float32);
}

/// Validates a single STQ post-SiLU SwiGLU clamp limit: must be a whole integer in `1..=128`.
pub fn checkSwigluLimit(limit: f32) !c_int {
    if (!std.math.isFinite(limit) or !(limit > 0) or @trunc(limit) != limit or limit > 128.0) {
        log.err("step5_vl: STQ routed MoE requires a whole swiglu_limit in 1..=128, got {d}\n", .{limit});
        return error.SwigluLimitNotWhole;
    }
    return @intFromFloat(limit);
}

/// Validates every routed MoE layer's `swiglu_limits[l]` upfront at STQ model load so a non-whole or out-of-range
/// clamp limit fails at load instead of on the first MoE forward.
pub fn validateExpertLimits(cfg: *const step5_config.Config) !void {
    for (0..cfg.num_hidden_layers) |l| {
        if (!cfg.isMoeLayer(l)) continue;
        _ = try checkSwigluLimit(cfg.swigluLimit(l));
    }
}

/// `routed` returning `[T, hidden]` in `out_dt`.
pub fn routedAs(s: mlx.mlx_stream, dec: exl3.format.Decode, limit: f32, rb: *const exl3.Ragged, x: Arr, picks: Arr, weights: Arr, out_dt: mlx.mlx_dtype) !Arr {
    var o: Ops = .{ .s = s };
    defer o.deinit();
    const sh = mlx.getShape(picks);
    const t = sh[0];
    const k = sh[1];
    const flat = try o.reshape(try o.cast(picks, .uint32), &.{t * k});
    const scores = try o.reshape(try o.cast(weights, .float32), &.{t * k});
    const xb = try o.cast(x, .bfloat16);
    const lim = try checkSwigluLimit(limit);
    try dec.requireTable();
    exl3.kernels.setDecodeParams(dec);
    const y = if (@as(usize, @intCast(t)) <= exl3.kernels.DECODE_ROWS_MAX)
        try o.own(try exl3.rate_groups.moeDecodePostSiluClamped(s, xb, rb, flat, scores, k, .float32, null, null, lim))
    else blk: {
        const signed_lim = try exl3.signedClampLimit(.post_silu, lim);
        break :blk try o.own(try exl3.rate_groups.moePrefillEarlyTo(s, xb, rb, flat, scores, k, signed_lim, null, out_dt));
    };
    return o.result(try o.reshape(try o.cast(y, out_dt), &.{ t, mlx.getShape(x)[1] }));
}

/// Host trellis embedding gather with LRU decoded block cache (used off-engine or as CPU oracle).
pub const EmbedGather = struct {
    words: []u16,
    suh: []u16,
    svh: []u16,
    dim: usize,
    vocab: usize,
    n: u32,
    dec: exl3.format.Decode,
    cache: ?*Blocks = null,

    const Blocks = struct {
        rows: []f32,
        block: []u32,
        used: []u64,
        tick: u64 = 0,

        const none = std.math.maxInt(u32);

        fn slot(c: *const Blocks, s: usize) []f32 {
            const w = c.rows.len / c.block.len;
            return c.rows[s * w ..][0..w];
        }

        fn touch(c: *Blocks, s: usize) void {
            c.tick += 1;
            c.used[s] = c.tick;
        }

        fn find(c: *Blocks, b: u32) ?[]f32 {
            const s = std.mem.indexOfScalar(u32, c.block, b) orelse return null;
            c.touch(s);
            return c.slot(s);
        }

        fn oldest(c: *const Blocks) usize {
            return std.mem.indexOfMin(u64, c.used);
        }
    };

    fn slotsFor(dim: usize, cache_bytes: u64) usize {
        return @intCast(cache_bytes / (dim * 128 * @sizeOf(f32)));
    }

    /// Bytes held by the host LRU block cache for `dim` and `budget`.
    pub fn cacheBytes(dim: usize, budget: u64) u64 {
        const slots = slotsFor(dim, budget);
        if (slots == 0) return 0;
        return @as(u64, slots) * (@as(u64, dim) * 128 * @sizeOf(f32) + @sizeOf(u32) + @sizeOf(u64));
    }

    pub const block_cache_bytes: u64 = 64 << 20;

    pub fn of(gpa: std.mem.Allocator, b: Bank) !EmbedGather {
        return ofWith(gpa, b, block_cache_bytes);
    }

    pub fn ofWith(gpa: std.mem.Allocator, b: Bank, cache_bytes: u64) !EmbedGather {
        for ([_]Arr{ b.w, b.suh, b.svh }) |a| try mlx.check(mlx.mlx_array_eval(a));
        const sh = mlx.getShape(b.w);
        if (sh.len != 4 or sh[0] != 1 or sh[1] <= 0 or sh[2] <= 0 or sh[3] <= 0) return error.BadExl3Shape;
        const dim: usize = @intCast(sh[1] * 16);
        const vocab: usize = @intCast(sh[2] * 16);
        if (dim % 128 != 0 or vocab % 128 != 0) return error.BadExl3Shape;
        const n: u32 = @intCast(sh[3]);
        if (mlx.mlx_array_size(b.suh) < dim or mlx.mlx_array_size(b.svh) < vocab) return error.BadExl3Shape;
        try b.dec.requireTable();
        const words_src = (mlx.mlx_array_data_uint16(b.w) orelse return error.HostRead)[0 .. (dim / 16) * (vocab / 16) * n];
        const suh_src: [*]const u16 = @ptrCast(mlx.mlx_array_data_float16(b.suh) orelse return error.HostRead);
        const svh_src: [*]const u16 = @ptrCast(mlx.mlx_array_data_float16(b.svh) orelse return error.HostRead);
        const words = try gpa.dupe(u16, words_src);
        errdefer gpa.free(words);
        const suh = try gpa.dupe(u16, suh_src[0..dim]);
        errdefer gpa.free(suh);
        const svh = try gpa.dupe(u16, svh_src[0..vocab]);
        errdefer gpa.free(svh);
        const slots = slotsFor(dim, cache_bytes);
        const cache: ?*Blocks = if (slots == 0) null else c: {
            const c = try gpa.create(Blocks);
            errdefer gpa.destroy(c);
            const kept = try gpa.alloc(f32, slots * dim * 128);
            errdefer gpa.free(kept);
            const block = try gpa.alloc(u32, slots);
            errdefer gpa.free(block);
            @memset(block, Blocks.none);
            const used = try gpa.alloc(u64, slots);
            @memset(used, 0);
            c.* = .{ .rows = kept, .block = block, .used = used };
            break :c c;
        };
        return .{ .words = words, .suh = suh, .svh = svh, .dim = dim, .vocab = vocab, .n = n, .dec = b.dec, .cache = cache };
    }

    pub fn deinit(self: *EmbedGather, gpa: std.mem.Allocator) void {
        gpa.free(self.words);
        gpa.free(self.suh);
        gpa.free(self.svh);
        if (self.cache) |c| {
            gpa.free(c.rows);
            gpa.free(c.block);
            gpa.free(c.used);
            gpa.destroy(c);
        }
    }

    pub fn rows(self: EmbedGather, gpa: std.mem.Allocator, ids: []const u32, out: []f32) !void {
        const d = self.dim;
        if (out.len != ids.len * d) return error.BadExl3Shape;
        for (ids) |id| if (id >= self.vocab) return error.TokenOutOfRange;
        const order = try gpa.alloc(u32, ids.len);
        defer gpa.free(order);
        for (order, 0..) |*o, i| o.* = @intCast(i);
        std.mem.sort(u32, order, ids, struct {
            fn lt(c: []const u32, a: u32, b: u32) bool {
                return c[a] < c[b];
            }
        }.lt);
        const ot = self.vocab / 16;
        const sub = try gpa.alloc(u16, (d / 16) * 8 * self.n);
        defer gpa.free(sub);
        const own = try gpa.alloc(f32, if (self.cache == null) d * 128 else 0);
        defer gpa.free(own);
        var i: usize = 0;
        while (i < order.len) {
            const b = ids[order[i]] / 128;
            if (ids[order[i]] >= self.vocab) return error.TokenOutOfRange;
            const blk = (if (self.cache) |c| c.find(b) else null) orelse blk: {
                const s: ?usize = if (self.cache) |c| c.oldest() else null;
                const into = if (s) |k| self.cache.?.slot(k) else own;
                if (s) |k| self.cache.?.block[k] = Blocks.none;
                for (0..d / 16) |tk| @memcpy(sub[tk * 8 * self.n ..][0 .. 8 * self.n], self.words[(tk * ot + b * 8) * self.n ..][0 .. 8 * self.n]);
                try exl3.linear.decodeDense(gpa, sub, self.suh, self.svh[b * 128 ..][0..128], d, 128, self.n, self.dec, into);
                if (s) |k| {
                    self.cache.?.block[k] = b;
                    self.cache.?.touch(k);
                }
                break :blk into;
            };
            while (i < order.len and ids[order[i]] / 128 == b) : (i += 1) {
                const row = order[i];
                const col = ids[row] % 128;
                for (0..d) |k| out[row * d + k] = blk[k * 128 + col];
            }
        }
    }
};

const testing = std.testing;

test "step5 stq: parseQuant accepts STQ pair_major and refuses pack-order or non-STQ codebooks" {
    const ok = try parseQuantText(testing.allocator,
        \\{"trunk_quant":{"format":"stq","k":4,"codebook":"spec1","window":15,"codebook_table":"spec1-w15","codebook_digest":"37f72431"},"expert_quant":{"format":"stq","k":2,"codebook":"pair1","window":16,"codebook_table":"pair1-w16-v1","codebook_digest":"c089b4eb","tile_order":"pair_major"}}
    );
    try testing.expect(ok.trunk != null);
    try testing.expect(ok.expert != null);
    try testing.expect(!ok.synthetic);

    try testing.expectError(error.Step5PackOrderRefused, parseQuantText(testing.allocator,
        \\{"expert_quant":{"format":"stq","k":2,"codebook":"pair1","window":16,"codebook_table":"pair1-w16-v1","codebook_digest":"c089b4eb","tile_order":"pack_order"}}
    ));
    try testing.expectError(error.Step5PackOrderRefused, parseQuantText(testing.allocator,
        \\{"expert_tile_order":"pack_order"}
    ));
    try testing.expectError(error.UnsupportedStep5Config, parseQuantText(testing.allocator,
        \\{"trunk_quant":{"format":"exl3","k":4,"codebook":"mcg","window":16}}
    ));
}

test "step5 stq: loadExperts refuses pack-order .trellis tensor by name" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    var w = model_weights.Weights.init(testing.allocator);
    defer w.deinit();
    var dummy = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(dummy);
    try mlx.check(mlx.mlx_zeros(&dummy, &[_]c_int{1}, 1, .uint16, s));
    const key = try testing.allocator.dupe(u8, "model.layers.3.mlp.switch_mlp.gate_proj.g0.trellis");
    errdefer testing.allocator.free(key);
    try w.map.put(key, dummy);
    try testing.expectError(error.Step5PackOrderRefused, loadExperts(&w, 3, s, testing.allocator));
}

test "step5 stq: EmbedGather enforces vocab % 128 == 0 and rejects any OOB token ID" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const dec = (try parseQuantText(testing.allocator,
        \\{"trunk_quant":{"format":"stq","k":4,"codebook":"spec1","window":15,"codebook_table":"spec1-w15","codebook_digest":"37f72431"}}
    )).trunk.?;

    // Non-multiple-of-128 vocab (4 * 16 = 64) must be refused.
    var bad_w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bad_w);
    try mlx.check(mlx.mlx_zeros(&bad_w, &[_]c_int{ 1, 8, 4, 64 }, 4, .uint16, s));
    var bad_suh = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bad_suh);
    try mlx.check(mlx.mlx_zeros(&bad_suh, &[_]c_int{ 1, 128 }, 2, .float16, s));
    var bad_svh = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bad_svh);
    try mlx.check(mlx.mlx_zeros(&bad_svh, &[_]c_int{ 1, 64 }, 2, .float16, s));
    try testing.expectError(error.BadExl3Shape, EmbedGather.ofWith(testing.allocator, .{
        .w = bad_w,
        .suh = bad_suh,
        .svh = bad_svh,
        .dec = dec,
    }, 0));

    // Non-multiple-of-128 dim (2 * 16 = 32) must also be refused (128-pt Hadamard).
    var bad_dim_w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bad_dim_w);
    try mlx.check(mlx.mlx_zeros(&bad_dim_w, &[_]c_int{ 1, 2, 8, 64 }, 4, .uint16, s));
    var bad_dim_suh = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(bad_dim_suh);
    try mlx.check(mlx.mlx_zeros(&bad_dim_suh, &[_]c_int{ 1, 32 }, 2, .float16, s));
    var ok_svh = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ok_svh);
    try mlx.check(mlx.mlx_zeros(&ok_svh, &[_]c_int{ 1, 128 }, 2, .float16, s));
    try testing.expectError(error.BadExl3Shape, EmbedGather.ofWith(testing.allocator, .{
        .w = bad_dim_w,
        .suh = bad_dim_suh,
        .svh = ok_svh,
        .dec = dec,
    }, 0));

    // Valid multiple-of-128 dim & vocab (8 * 16 = 128), k=4 -> n=64: OOB ID in non-first position must be rejected.
    var ok_w = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(ok_w);
    try mlx.check(mlx.mlx_zeros(&ok_w, &[_]c_int{ 1, 8, 8, 64 }, 4, .uint16, s));
    var gather = try EmbedGather.ofWith(testing.allocator, .{
        .w = ok_w,
        .suh = bad_suh,
        .svh = ok_svh,
        .dec = dec,
    }, 0);
    defer gather.deinit(testing.allocator);
    var out: [2 * 128]f32 = @splat(0);
    try testing.expectError(error.TokenOutOfRange, gather.rows(testing.allocator, &.{ 0, 128 }, &out));
    try gather.rows(testing.allocator, &.{ 0, 127 }, &out);
}

test "step5 stq: routedAs rejects non-whole swiglu limit" {
    const s = mlx.mlx_default_cpu_stream_new();
    defer _ = mlx.mlx_stream_free(s);
    const dec = (try parseQuantText(testing.allocator,
        \\{"expert_quant":{"format":"stq","k":2,"codebook":"pair1","window":16,"codebook_table":"pair1-w16-v1","codebook_digest":"c089b4eb","tile_order":"pair_major"}}
    )).expert.?;
    var x = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(x);
    try mlx.check(mlx.mlx_zeros(&x, &[_]c_int{ 1, 32 }, 2, .bfloat16, s));
    var picks = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(picks);
    try mlx.check(mlx.mlx_zeros(&picks, &[_]c_int{ 1, 2 }, 2, .uint32, s));
    var weights = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(weights);
    try mlx.check(mlx.mlx_zeros(&weights, &[_]c_int{ 1, 2 }, 2, .float32, s));
    var empty_rb: exl3.Ragged = .{};
    try testing.expectError(error.SwigluLimitNotWhole, routedAs(s, dec, 7.5, &empty_rb, x, picks, weights, .float32));
    try testing.expectError(error.SwigluLimitNotWhole, routedAs(s, dec, 0.0, &empty_rb, x, picks, weights, .float32));
    try testing.expectError(error.SwigluLimitNotWhole, routedAs(s, dec, 129.0, &empty_rb, x, picks, weights, .float32));
    try testing.expectError(error.SwigluLimitNotWhole, routedAs(s, dec, std.math.nan(f32), &empty_rb, x, picks, weights, .float32));

    var cfg = try step5_config.parseText(step5_config.tiny_oracle_config);
    try validateExpertLimits(&cfg);
    cfg.swiglu_limits[4] = 7.5;
    try testing.expectError(error.SwigluLimitNotWhole, validateExpertLimits(&cfg));
    cfg.swiglu_limits[4] = 129.0;
    try testing.expectError(error.SwigluLimitNotWhole, validateExpertLimits(&cfg));
}

test "step5 router: rows=1 and rows=4 match exact f32 picks and weights even when TF32 is enabled on NAX" {
    try mlx.requireGpu();
    const step5_held = @import("step5_held.zig");
    const test_support = @import("../test_support.zig");
    const matmul = @import("../tensor/matmul.zig");
    const fwd = @import("step5_forward.zig");

    step5_held.releaseHeld();
    const was = mlx.engine.enabled;
    defer test_support.restoreEngine(was);
    mlx.engine.enabled = true;
    defer {
        mlx.engine.close();
        mlx.engine.trim();
    }
    matmul.cacheTf32ForTest(true);
    defer matmul.cacheTf32ForTest(null);

    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();

    const a = testing.allocator;
    const e_num: usize = 32;
    const h: usize = 128;
    const rows_max: usize = 8; // Covers both `rows=4` (`<= verify_rows_max`, mmByRow) and `rows=8` (batched NAX exactF32).
    const top_k: usize = 8;

    // Construct F32 gate weights where pairs of experts differ only in mantissa bits 12..18 (below TF32's 10-bit
    // mantissa truncation). Without `mlx.engine.exactF32()` around `routeLayer`, `rows=8` truncates operands on NAX
    // TF32 tiles while `rows=1` runs exact f32 GEMV, flipping top-k picks and diverging weights.
    const x_host = try a.alloc(f32, rows_max * h);
    defer a.free(x_host);
    const gate_host = try a.alloc(f32, e_num * h);
    defer a.free(gate_host);
    const bias_host = try a.alloc(f32, e_num);
    defer a.free(bias_host);

    for (0..rows_max) |r| {
        for (0..h) |c| {
            // Exact BF16-representable +1/-1 pattern so `1 + delta` vs `1 - delta` cancels the large baseline 1.0
            // in exact f32 (dot = 128 * delta in [0.002, 0.0625]), while TF32 rounds both `1 ± delta` to 1.0 (dot = 0).
            x_host[r * h + c] = if ((c & 1) == 0) 1.0 else -1.0;
        }
    }
    for (0..e_num) |e| {
        bias_host[e] = 0.0;
        // `delta <= 32 * 2^-16 = 2^-11` = half a TF32 ULP at 1.0 (LSB=0 -> RNE rounds 1 ± delta to exact 1.0 in TF32!).
        const delta: f32 = @as(f32, @floatFromInt(e + 1)) * (1.0 / 65536.0);
        for (0..h) |c| {
            gate_host[e * h + c] = if ((c & 1) == 0) (1.0 + delta) else (1.0 - delta);
        }
    }

    var o: Ops = .{ .s = es };
    defer o.deinit();
    const x8 = try o.cast(try o.own(try mlx.newData(x_host.ptr, &.{ @intCast(rows_max), @intCast(h) }, .float32)), .bfloat16);
    const gate = try o.own(try mlx.newData(gate_host.ptr, &.{ @intCast(e_num), @intCast(h) }, .float32));
    const bias = try o.own(try mlx.newData(bias_host.ptr, &.{@intCast(e_num)}, .float32));

    var cfg: step5_config.Config = .{};
    cfg.moe_num_experts = e_num;
    cfg.moe_top_k = top_k;
    cfg.norm_expert_weight = true;
    cfg.moe_router_scaling_factor = 3.0;
    const moe: fwd.Moe = .{
        .gate = gate,
        .router_bias = bias,
        .gate_proj = .{ .ctx = null },
        .up_proj = .{ .ctx = null },
        .down_proj = .{ .ctx = null },
        .share = undefined,
    };

    const x1_ref = try o.contiguous(try o.slice(x8, 0, 0, 1));
    const r1 = try fwd.routeLayer(&o, a, &cfg, moe, x1_ref, null, null);
    const p1_c = try o.contiguous(try o.cast(r1.picks, .uint32));
    const w1_c = try o.contiguous(try o.cast(r1.weights, .float32));
    try mlx.check(mlx.mlx_array_eval(p1_c));
    try mlx.check(mlx.mlx_array_eval(w1_c));
    const p1 = (mlx.mlx_array_data_uint32(p1_c) orelse return error.HostRead)[0..top_k];
    const w1 = (mlx.mlx_array_data_float32(w1_c) orelse return error.HostRead)[0..top_k];

    for ([_]usize{ 4, 8 }) |rows| {
        const xr = if (rows == rows_max) x8 else try o.contiguous(try o.slice(x8, 0, 0, @intCast(rows)));
        const rr = try fwd.routeLayer(&o, a, &cfg, moe, xr, null, null);
        const pr_c = try o.contiguous(try o.cast(rr.picks, .uint32));
        const wr_c = try o.contiguous(try o.cast(rr.weights, .float32));
        try mlx.check(mlx.mlx_array_eval(pr_c));
        try mlx.check(mlx.mlx_array_eval(wr_c));
        const pr = (mlx.mlx_array_data_uint32(pr_c) orelse return error.HostRead)[0 .. rows * top_k];
        const wr = (mlx.mlx_array_data_float32(wr_c) orelse return error.HostRead)[0 .. rows * top_k];
        for (0..rows) |r| {
            try testing.expectEqualSlices(u32, p1, pr[r * top_k ..][0..top_k]);
            for (0..top_k) |k| {
                if (rows <= @as(usize, @intCast(fwd.verify_rows_max))) {
                    try testing.expectEqual(@as(u32, @bitCast(w1[k])), @as(u32, @bitCast(wr[r * top_k + k])));
                } else {
                    try testing.expectApproxEqAbs(w1[k], wr[r * top_k + k], 1e-6);
                }
            }
        }
    }
}

test "step5 router: mmByRow makes dense BF16 linearBf16 rows=2..4 bit-identical to 1-row decode" {
    try mlx.requireGpu();
    const step5_held = @import("step5_held.zig");
    const test_support = @import("../test_support.zig");
    const fwd = @import("step5_forward.zig");

    step5_held.releaseHeld();
    const was = mlx.engine.enabled;
    defer test_support.restoreEngine(was);
    mlx.engine.enabled = true;
    defer {
        mlx.engine.close();
        mlx.engine.trim();
    }

    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();

    const a = testing.allocator;
    const max_t: usize = @intCast(fwd.verify_rows_max);
    const k_dim: usize = 512;
    const n_dim: usize = 256;

    const x_h = try a.alloc(f32, max_t * k_dim);
    defer a.free(x_h);
    const w_h = try a.alloc(f32, n_dim * k_dim);
    defer a.free(w_h);
    // Construct BF16 dot products whose exact sums sit at BF16 halfway boundaries (`1.0 + 1/256`) with
    // large cancelling terms across K-lanes so different K-reduction orders (`gemv` at T=1 vs `gemv_wide` at T=2..4)
    // flip by 1 BF16 ULP unless `mmByRow` runs every verify row on the 1-row `gemv` kernel.
    for (0..max_t) |r| {
        for (0..k_dim) |c| x_h[r * k_dim + c] = if (r == 0) 1.0 else if ((c & 1) == 0) 1.0 else -1.0;
    }
    for (0..n_dim) |j| {
        @memset(w_h[j * k_dim ..][0..k_dim], 0.0);
        // `65536.0 + 1/256 == 65536.0` in FP32, whereas `(65536.0 - 65536.0) + 1/256 + 1/256 == 1/128` (1 BF16 ULP at 1.0).
        // Sweeping the negative cancel and tiny-term offsets across K guarantees hitting the lane-stride difference
        // between 1-row `gemv` (`T=1`) and `gemv_wide` (`T=2..4`) unless `mmByRow` dispatches 1-row `gemv` per row.
        const neg_pos: usize = 4 + (j % 32) * 4;
        const tiny_pos: usize = 160 + (j / 32) * 32;
        w_h[j * k_dim + 0] = 65536.0;
        w_h[j * k_dim + 1] = 1.0;
        w_h[j * k_dim + neg_pos] = -65536.0;
        w_h[j * k_dim + tiny_pos] = 1.0 / 256.0;
        w_h[j * k_dim + tiny_pos + 1] = 1.0 / 256.0;
    }

    var o: Ops = .{ .s = es };
    defer o.deinit();
    const x_all = try o.cast(try o.own(try mlx.newData(x_h.ptr, &.{ @intCast(max_t), @intCast(k_dim) }, .float32)), .bfloat16);
    const w_bf = try o.cast(try o.own(try mlx.newData(w_h.ptr, &.{ @intCast(n_dim), @intCast(k_dim) }, .float32)), .bfloat16);
    try mlx.check(mlx.mlx_array_eval(x_all));
    try mlx.check(mlx.mlx_array_eval(w_bf));

    // Compute 1-row reference outputs for each row 0..max_t.
    const ref_bits = try a.alloc(u32, max_t * n_dim);
    defer a.free(ref_bits);
    for (0..max_t) |r| {
        const xr = try o.contiguous(try o.slice(x_all, 0, @intCast(r), @intCast(r + 1)));
        const y1 = try o.contiguous(try o.cast(try fwd.linearBf16(&o, xr, .{ .w = w_bf }), .float32));
        try mlx.check(mlx.mlx_array_eval(y1));
        const d1 = (mlx.mlx_array_data_float32(y1) orelse return error.HostRead)[0..n_dim];
        for (d1, 0..) |v, j| ref_bits[r * n_dim + j] = @bitCast(v);
    }

    // Every verify width 2..=verify_rows_max must match 1-row decode bit-for-bit (0 BF16 ULP delta).
    for (2..max_t + 1) |t| {
        const xt = try o.contiguous(try o.slice(x_all, 0, 0, @intCast(t)));
        const yt = try o.contiguous(try o.cast(try fwd.linearBf16(&o, xt, .{ .w = w_bf }), .float32));
        try mlx.check(mlx.mlx_array_eval(yt));
        const dt = (mlx.mlx_array_data_float32(yt) orelse return error.HostRead)[0 .. t * n_dim];
        for (0..t) |r| {
            for (0..n_dim) |j| {
                try testing.expectEqual(ref_bits[r * n_dim + j], @as(u32, @bitCast(dt[r * n_dim + j])));
            }
        }
    }
}

test "step5 stq: streamed STQ matches resident STQ byte-for-byte across decode, multi-group, and wide prefill (STEP5_STQ_TINY)" {
    const dir_ptr = std.c.getenv("STEP5_STQ_TINY") orelse return error.SkipZigTest;
    const dir = std.mem.span(dir_ptr);
    try mlx.requireGpu();

    const step5_held = @import("step5_held.zig");
    const step5_load = @import("step5_load.zig");
    const step5_model = @import("step5_model.zig");
    const model_parse = @import("../model_parse.zig");
    const expert_plan = @import("../expert_plan.zig");
    const expert_stream = @import("../expert_stream.zig");
    const test_support = @import("../test_support.zig");

    step5_held.releaseHeld();
    const was = mlx.engine.enabled;
    const was_own = mlx.engine.own_weights;
    defer {
        mlx.engine.own_weights = was_own;
        test_support.restoreEngine(was);
    }
    mlx.engine.enabled = true;
    mlx.engine.own_weights = true;
    defer {
        mlx.engine.close();
        mlx.engine.trim();
    }

    const es = mlx.engine.stream();
    const scope = mlx.engine.enter(es);
    defer scope.end();

    const a = testing.allocator;
    const io = std.Io.Threaded.global_single_threaded.io();
    var cfg = try model_parse.parseConfig(io, a, dir);
    defer cfg.deinit(a);
    const own = cfg.step5 orelse return error.Step5ConfigMissing;
    const quant = try readQuant(io, a, dir);
    if (quant.expert) |dec| try exl3.kernels.prepareGemmNax(dec, .tile_major, es);
    if (quant.trunk) |dec| try exl3.kernels.prepareGemmNax(dec, .pack, es);

    // 1. Resident STQ baseline (`moeStqRouted`, rounds routed sum to BF16).
    cfg.expert_streaming = false;
    var w_res = (try step5_load.weights(io, a, dir, &cfg, false)) orelse return error.Step5ExpertLayout;
    defer w_res.deinit();
    var m_res = try step5_model.Model.initWith(a, own, &w_res, es, .{ .quant = quant });
    defer m_res.deinit();

    // 2. Streamed STQ geometry & per-expert byte size (`Model.initWith` mutates its weights map on pack/drop).
    cfg.expert_streaming = true;
    const per_exp = (try expert_plan.expertBillFor(a, dir, cfg.expertGeometry(), .exl3_k4)).expert_bytes;

    const runLogitsBits = struct {
        fn run(alloc: std.mem.Allocator, mdl: *step5_model.Model, eng: ?*expert_stream.Engine, ids: []const u32) ![]u32 {
            mdl.reset();
            if (eng) |e| e.beginForward();
            defer if (eng) |e| e.finishForward(ids.len);
            const logits = try mdl.forwardReadout(ids, .all);
            defer _ = mlx.mlx_array_free(logits);
            var c = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(c);
            try mlx.check(mlx.mlx_contiguous(&c, logits, false, mdl.s));
            try mlx.check(mlx.mlx_array_eval(c));
            const n = mlx.mlx_array_size(c);
            const raw = (mlx.mlx_array_data_float32(c) orelse return error.HostRead)[0..n];
            const out = try alloc.alloc(u32, n);
            for (raw, out) |v, *d| d.* = @bitCast(v);
            return out;
        }
    }.run;

    const ids_1 = [_]u32{7};
    const ids_4 = [_]u32{ 3, 19, 42, 107 };
    var ids_20: [20]u32 = undefined;
    for (&ids_20, 0..) |*id, i| id.* = @intCast((i * 17 + 5) % own.vocab_size);

    const res_1 = try runLogitsBits(a, m_res, null, &ids_1);
    defer a.free(res_1);
    const res_4 = try runLogitsBits(a, m_res, null, &ids_4);
    defer a.free(res_4);
    const res_20 = try runLogitsBits(a, m_res, null, &ids_20);
    defer a.free(res_20);

    // Case A: Single-group streamed (`slots = 4 < 8`, exercises Branch 2 on 1-row decode & Branch 1/3 on 20-row prefill).
    {
        var w_str = (try step5_load.weights(io, a, dir, &cfg, false)) orelse return error.Step5ExpertLayout;
        defer w_str.deinit();
        const cache_bytes = 4 * @as(u64, cfg.expertLayerCount()) * per_exp;
        var eng = try expert_stream.Engine.initWithOptions(a, dir, cfg.expertGeometry(), cache_bytes, es, .{ .layout = .exl3_k4, .tile_major = true });
        defer eng.deinit();
        try testing.expect(!eng.plan.resident);
        var m_str = try step5_model.Model.initWith(a, own, &w_str, es, .{ .experts = &eng, .quant = quant });
        defer m_str.deinit();

        const str_1 = try runLogitsBits(a, m_str, &eng, &ids_1);
        defer a.free(str_1);
        try testing.expectEqualSlices(u32, res_1, str_1);

        const str_20 = try runLogitsBits(a, m_str, &eng, &ids_20);
        defer a.free(str_20);
        try testing.expectEqualSlices(u32, res_20, str_20);
    }

    // Case B: Tight cache (`slots = 2 < 8`) forcing multi-group accumulation (`n_groups > 1`, Branch 3) on 4-row batch.
    {
        var w_str = (try step5_load.weights(io, a, dir, &cfg, false)) orelse return error.Step5ExpertLayout;
        defer w_str.deinit();
        const cache_bytes = 2 * @as(u64, cfg.expertLayerCount()) * per_exp;
        var eng = try expert_stream.Engine.initWithOptions(a, dir, cfg.expertGeometry(), cache_bytes, es, .{ .layout = .exl3_k4, .tile_major = true });
        defer eng.deinit();
        try testing.expect(!eng.plan.resident);
        try testing.expect(eng.slotsPerLayer() <= 2);
        var m_str = try step5_model.Model.initWith(a, own, &w_str, es, .{ .experts = &eng, .quant = quant });
        defer m_str.deinit();

        const str_4 = try runLogitsBits(a, m_str, &eng, &ids_4);
        defer a.free(str_4);
        try testing.expectEqualSlices(u32, res_4, str_4);
    }
}

test "step5 stq: 17..32-row applyStored and applyWith route through projectRowsI8 with parity and clean fallback" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);

    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const alloc = arena.allocator();

    const in_dim: usize = 256;
    const out_dim: usize = 256;
    const n_pack: u32 = 64; // K4
    var prng = std.Random.DefaultPrng.init(0x5732);
    const tb = try trunk_stq.TestBank.init(alloc, prng.random(), in_dim, out_dim, n_pack);
    const raw = try tb.tensors();
    defer for (raw) |a| {
        _ = mlx.mlx_array_free(a);
    };

    var o: Ops = .{ .s = s };
    defer o.deinit();
    const w4 = try o.reshape(raw[0], &.{ 1, @intCast(in_dim / 16), @intCast(out_dim / 16), @intCast(n_pack) });
    const suh2 = try o.reshape(raw[1], &.{ 1, @intCast(in_dim) });
    const svh2 = try o.reshape(raw[2], &.{ 1, @intCast(out_dim) });
    const dec = exl3.format.Decode.tabled(.spec1, .w15);
    const bank: Bank = .{ .w = w4, .suh = suh2, .svh = svh2, .dec = dec };

    const max_m: usize = 32;
    const x_host = try alloc.alloc(f32, max_m * in_dim);
    for (x_host) |*v| v.* = (prng.random().float(f32) * 2.0 - 1.0) * 0.5;
    const x_f32_all = try o.own(mlx.mlx_array_new_data(x_host.ptr, &[_]c_int{ @intCast(max_m), @intCast(in_dim) }, 2, .float32));
    const x_bf16_all = try o.cast(x_f32_all, .bfloat16);

    // 1-row exact reference across all 32 rows.
    const ref_rows = try alloc.alloc(f32, max_m * out_dim);
    for (0..max_m) |r| {
        var ro: Ops = .{ .s = s };
        defer ro.deinit();
        const xr = try ro.slice(x_f32_all, 0, @intCast(r), @intCast(r + 1));
        const yr = try ro.contiguous(try applyWith(&ro, xr, bank, false));
        try mlx.check(mlx.mlx_array_eval(yr));
        const ptr = mlx.mlx_array_data_float32(yr) orelse return error.HostRead;
        @memcpy(ref_rows[r * out_dim ..][0..out_dim], ptr[0..out_dim]);
    }

    const on_nax = exl3.kernels.gemmNaxOn();
    const Check = struct {
        fn relL2(got_arr: Arr, ref: []const f32, rows: usize, cols: usize, stream: mlx.mlx_stream) !f64 {
            var co: Ops = .{ .s = stream };
            defer co.deinit();
            const gf = try co.contiguous(try co.cast(got_arr, .float32));
            try mlx.check(mlx.mlx_array_eval(gf));
            const gp = mlx.mlx_array_data_float32(gf) orelse return error.HostRead;
            var sq_diff: f64 = 0;
            var sq_ref: f64 = 0;
            for (0..rows * cols) |i| {
                const d: f64 = @as(f64, gp[i]) - @as(f64, ref[i]);
                sq_diff += d * d;
                sq_ref += @as(f64, ref[i]) * @as(f64, ref[i]);
            }
            return @sqrt(sq_diff) / @max(@sqrt(sq_ref), 1e-6);
        }
    };

    try dec.requireTable();
    exl3.kernels.setDecodeParams(dec);

    const gscope = try exl3.linear.GemmScope.begin();
    defer gscope.end();

    for ([_]usize{ 16, 17, 24, 32 }) |m| {
        var mo: Ops = .{ .s = s };
        defer mo.deinit();
        const xm_f32 = try mo.slice(x_f32_all, 0, 0, @intCast(m));
        const xm_bf16 = try mo.slice(x_bf16_all, 0, 0, @intCast(m));

        const expect_row32 = on_nax and m > @as(usize, @intCast(exl3.project_rows.ROWS_NAX_BF16_MAX));
        try testing.expectEqual(expect_row32, joinedRow32(xm_bf16));
        try testing.expectEqual(
            expect_row32 and exl3.kernels.int8PrefillActive(),
            exl3.project_rows.projectRowsI8Serves(xm_bf16, bank.w, bank.suh, bank.svh, .{ .exact = true, .wide = true, .i8_row32 = true }),
        );

        const tol: f64 = if (expect_row32) 0.05 else 0.02;

        const y_stored = try applyStored(&mo, xm_bf16, bank);
        try testing.expectEqual(mlx.mlx_dtype.bfloat16, mlx.mlx_array_dtype(y_stored));
        try testing.expectEqualSlices(c_int, &.{ @intCast(m), @intCast(out_dim) }, mlx.getShape(y_stored));
        try testing.expect(try Check.relL2(y_stored, ref_rows, m, out_dim, s) <= tol);

        for ([_]bool{ false, true }) |lm_nax| {
            const y_f32 = try applyWith(&mo, xm_f32, bank, lm_nax);
            try testing.expectEqual(mlx.mlx_dtype.float32, mlx.mlx_array_dtype(y_f32));
            try testing.expectEqualSlices(c_int, &.{ @intCast(m), @intCast(out_dim) }, mlx.getShape(y_f32));
            try testing.expect(try Check.relL2(y_f32, ref_rows, m, out_dim, s) <= tol);
        }
    }

    // Verify clean chunked BF16/SIMD fallback when INT8 prefill is disabled (0 BadExl3Shape).
    if (on_nax) {
        const prev_i8 = exl3.kernels.int8_prefill_force;
        exl3.kernels.int8_prefill_force = false;
        defer exl3.kernels.int8_prefill_force = prev_i8;
        for ([_]usize{ 17, 24, 32 }) |m| {
            var mo: Ops = .{ .s = s };
            defer mo.deinit();
            const xm_f32 = try mo.slice(x_f32_all, 0, 0, @intCast(m));
            const xm_bf16 = try mo.slice(x_bf16_all, 0, 0, @intCast(m));
            try testing.expect(!exl3.project_rows.projectRowsI8Serves(xm_bf16, bank.w, bank.suh, bank.svh, .{ .exact = true, .wide = true, .i8_row32 = true }));
            const ys = try applyStored(&mo, xm_bf16, bank);
            try testing.expect(try Check.relL2(ys, ref_rows, m, out_dim, s) <= 0.02);
            for ([_]bool{ false, true }) |lm_nax| {
                const yf = try applyWith(&mo, xm_f32, bank, lm_nax);
                try testing.expect(try Check.relL2(yf, ref_rows, m, out_dim, s) <= 0.02);
            }
        }
    }
}
