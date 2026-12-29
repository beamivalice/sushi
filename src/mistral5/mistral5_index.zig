//! Causal DSA. Each FP8 query head and cached key owns one 132-byte row.
const std = @import("std");
const api = @import("../tensor/api.zig");
const A = api.Arr;
const mlp = @import("mistral5_mlp.zig");
const rep_stage = @import("../rep_stage.zig");

const sparse = @import("../sparse_select.zig");
pub const topk = 2048;
pub const TopkLoad = sparse.TopkLoad;

const msl = @import("msl.zig").idx;
pub const fp8_header = msl.fp8_header;
pub const norm_source = msl.norm_source;
pub const quant_source = msl.quant_source;
pub const score_source = msl.score_source;
pub const score_nax_source = msl.score_nax_source;
pub const score_mma_source = msl.score_mma_source;
pub const quant_batch_source = msl.quant_batch_source;
pub const score_batch_source = msl.score_batch_source;
pub const batch_wave = msl.batch_wave;
pub const specs = msl.specs;

pub const Norm = struct { w: A, bias: A };
pub const Weights = struct {
    q_input_norm: Norm,
    wq_b: @import("mistral5_weights.zig").DenseLin,
    wk: A,
    wk_lora: ?@import("mistral5_weights.zig").LoraGpu = null,
    k_norm: Norm,
    weights_proj: A,
    weights_proj_lora: ?@import("mistral5_weights.zig").LoraGpu = null,
};

fn norm(x: A, p: Norm, eps: f32) !A {
    const dims = api.getShape(x);
    try mlp.check(p.w, .bfloat16, dims[1..]);
    try mlp.check(p.bias, .bfloat16, dims[1..]);
    var cfg: api.KernelConfig = .{ .grid = .{ 256, dims[0], 1 }, .group = .{ 256, 1, 1 } };
    try cfg.addOutput(dims, .bfloat16);
    try cfg.addTemplate("EPS", .{ .int = @bitCast(eps) });
    return api.launch1(try mlp.kernel(specs[0]), &.{ x, p.w, p.bias }, &cfg);
}

pub fn capacity(cache: A, width: c_int, p0: c_int, t: c_int) !void {
    const dims = api.getShape(cache);
    if (api.dtype(cache) != .uint8 or dims.len != 2 or dims[1] != width or p0 < 0 or t <= 0 or dims[0] - t < p0) return error.TensorShape;
}

/// A null result requests dense causal attention. The key cache still advances.
/// Derives model dim (3072 Nano / 5632 Flash) and index head count (4 Nano / 8 Flash) from inputs.
pub fn forward(s: api.Stream, x: A, w: Weights, cache: A, p0: c_int) !?A {
    return forwardWithEps(s, x, w, cache, p0, 1e-6);
}

pub fn forwardWithEps(s: api.Stream, x: A, w: Weights, cache: A, p0: c_int, eps: f32) !?A {
    const dims = api.getShape(x);
    if (dims.len != 2) return error.TensorShape;
    try capacity(cache, 132, p0, dims[0]);
    var proj = try projectBatch(s, x, w, eps, p0 + dims[0] > topk);
    defer proj.deinit();
    return selectFromBatch(s, &proj, 0, dims[0], cache, p0, .solo);
}

pub const BatchProj = struct {
    kn: A,
    scores: ?struct { fq: A, weights: A } = null,

    pub fn deinit(self: *BatchProj) void {
        api.free(self.kn);
        if (self.scores) |q| {
            api.free(q.fq);
            api.free(q.weights);
        }
    }
};

/// Caller owns the normalized keys for all joined slots.
pub fn projectKeys(s: api.Stream, x: A, w: Weights, eps: f32) !A {
    const x_dims = api.getShape(x);
    if (x_dims.len != 2 or x_dims[0] <= 0 or x_dims[1] <= 0 or api.dtype(x) != .bfloat16 or !(eps > 0)) return error.TensorShape;
    const t = x_dims[0];
    const k_raw = try mlp.linear(x, w.wk);
    const k = try @import("mistral5_forward.zig").applyLoraConsumeBase(s, k_raw, x, w.wk_lora, null);
    defer api.free(k);
    try mlp.check(k, .bfloat16, &.{ t, 128 });
    return norm(k, w.k_norm, eps);
}

pub fn writeIndexKeys(s: api.Stream, x: A, w: Weights, cache: A, p0: c_int, eps: f32) !void {
    const dims = api.getShape(x);
    if (dims.len != 2) return error.TensorShape;
    try capacity(cache, 132, p0, dims[0]);
    const kn = try projectKeys(s, x, w, eps);
    defer api.free(kn);
    try writeKeysSlice(kn, 0, dims[0], cache, p0);
}

/// Request scores if any slot ends beyond topk.
pub fn projectBatch(s: api.Stream, x: A, w: Weights, eps: f32, need_scores: bool) !BatchProj {
    const kn = try projectKeys(s, x, w, eps);
    const x_dims = api.getShape(x);
    const t = x_dims[0];
    errdefer api.free(kn);
    if (!need_scores) return .{ .kn = kn };
    const dim = x_dims[1];
    const wp_dims = api.getShape(w.weights_proj);
    if (wp_dims.len != 2 or wp_dims[0] <= 0 or wp_dims[0] > 64 or wp_dims[1] != dim or api.dtype(w.weights_proj) != .bfloat16) return error.TensorShape;
    const n_heads = wp_dims[0];
    const xn = try norm(x, w.q_input_norm, eps);
    defer api.free(xn);
    var ops: @import("../tensor_ops.zig").Ops = .{ .s = s };
    defer ops.deinit();
    const q = try @import("mistral5_forward.zig").linear(&ops, xn, w.wq_b);
    try mlp.check(q, .bfloat16, &.{ t, n_heads * 128 });
    const zero = try api.newData(&@as(i32, 0), &.{1}, .int32);
    defer api.free(zero);
    if (t > @divTrunc(@as(c_int, std.math.maxInt(c_int)), n_heads)) return error.TensorShape;
    var cfg: api.KernelConfig = .{ .grid = .{ 32, t * n_heads, 1 }, .group = .{ 32, 1, 1 } };
    try cfg.addOutput(&.{ t * n_heads, 132 }, .uint8);
    const fq = try api.launch1(try mlp.kernel(specs[1]), &.{ q, zero }, &cfg);
    errdefer api.free(fq);
    const weights_raw = try mlp.linear(x, w.weights_proj);
    const weights = try @import("mistral5_forward.zig").applyLoraConsumeBase(s, weights_raw, x, w.weights_proj_lora, null);
    errdefer api.free(weights);
    try mlp.check(weights, .bfloat16, &.{ t, n_heads });
    return .{ .kn = kn, .scores = .{ .fq = fq, .weights = weights } };
}

pub fn writeKeysSlice(keys: A, row_off: c_int, rows: c_int, cache: A, p0: c_int) !void {
    try capacity(cache, 132, p0, rows);
    const start = try api.newData(&p0, &.{1}, .int32);
    defer api.free(start);
    try quantizeSlice(keys, row_off, rows, cache, start);
}

fn quantizeSlice(keys: A, row_off: c_int, t: c_int, cache: A, start: A) !void {
    const dims = api.getShape(keys);
    if (dims.len != 2 or dims[1] != 128 or api.dtype(keys) != .bfloat16 or row_off < 0 or row_off > dims[0] - t) return error.TensorShape;
    const view = @import("mistral5_model.zig").rows;
    const kn = try view(keys, @intCast(row_off), @intCast(row_off + t));
    defer api.free(kn);
    var cfg: api.KernelConfig = .{ .grid = .{ 32, t, 1 }, .group = .{ 32, 1, 1 } };
    try cfg.addOutput(api.getShape(cache), .uint8);
    const quant = try mlp.kernel(specs[1]);
    try api.launchInPlace(quant, &.{ kn, start }, &cfg, &.{cache});
}

pub fn quantizeBatch(keys: A, row_off: c_int, rows: c_int, caches: []const A, meta_arr: A) !void {
    if (caches.len < 2 or caches.len > batch_wave or rows <= 0) return error.TensorShape;
    const dims = api.getShape(keys);
    if (dims.len != 2 or dims[1] != 128 or api.dtype(keys) != .bfloat16 or row_off < 0 or row_off > dims[0] - rows) return error.TensorShape;
    const view = @import("mistral5_model.zig").rows;
    const kn = try view(keys, @intCast(row_off), @intCast(row_off + rows));
    defer api.free(kn);
    var dsts: [batch_wave]A = undefined;
    var cfg: api.KernelConfig = .{ .grid = .{ 32, rows, 1 }, .group = .{ 32, 1, 1 } };
    for (0..batch_wave) |i| {
        const c = caches[@min(i, caches.len - 1)];
        dsts[i] = c;
        try cfg.addOutput(api.getShape(c), .uint8);
    }
    try api.launchInPlace(try mlp.kernel(specs[5]), &.{ kn, meta_arr }, &cfg, &dsts);
}

fn selectScoresForSlot(s: api.Stream, proj: *const BatchProj, row_off: c_int, t: c_int, cache: A, p0: c_int, load: TopkLoad) !A {
    const view = @import("mistral5_model.zig").rows;
    const start = try api.newData(&p0, &.{1}, .int32);
    defer api.free(start);
    const n = p0 + t;
    const scores = proj.scores.?;
    const n_heads = api.getShape(scores.weights)[1];
    const fq = try view(scores.fq, @intCast(row_off * n_heads), @intCast((row_off + t) * n_heads));
    defer api.free(fq);
    const weights = try view(scores.weights, @intCast(row_off), @intCast(row_off + t));
    defer api.free(weights);
    if (n > std.math.maxInt(c_int) / 32) return error.TensorShape;
    const plan = scoreTiles(n, t, n_heads, t >= 4096 and @import("sushi_device").current().has(.matrix_g17));
    const tile = plan.width;
    if (t <= tile) return try selectTile(s, fq, cache, weights, start, p0, t, n_heads, load);

    const allocator = std.heap.c_allocator;
    const parts = try allocator.alloc(A, plan.count(t));
    defer allocator.free(parts);
    var count: usize = 0;
    defer for (parts[0..count]) |part| api.free(part);
    var row: c_int = 0;
    while (row < t) {
        const chunk = plan.next(t - row);
        const pos = p0 + row;
        const offset = try api.newData(&pos, &.{1}, .int32);
        defer api.free(offset);
        const queries = try api.slice(fq, &.{ row * n_heads, 0 }, &.{ (row + chunk) * n_heads, 132 }, &.{ 1, 1 });
        defer api.free(queries);
        const w_chunk = try api.slice(weights, &.{ row, 0 }, &.{ row + chunk, n_heads }, &.{ 1, 1 });
        defer api.free(w_chunk);
        parts[count] = try selectTile(s, queries, cache, w_chunk, offset, pos, chunk, n_heads, .shared);
        count += 1;
        row += chunk;
    }
    return try api.concat(parts, 0);
}

/// Quantize all wave index keys in one dispatch and batch short sparse score+topk passes.
pub fn selectWave(
    s: api.Stream,
    proj: *const BatchProj,
    row_off: c_int,
    caches: []const A,
    positions: []const c_int,
    row_counts: []const c_int,
    kv_meta: A,
    picks_out: []?A,
    load: TopkLoad,
) !void {
    if (caches.len < 2 or caches.len > batch_wave or positions.len != caches.len or row_counts.len != caches.len or picks_out.len != caches.len) return error.TensorShape;
    var req_offs: [batch_wave]c_int = undefined;
    var total_rows: c_int = 0;
    for (0..caches.len) |i| {
        try capacity(caches[i], 132, positions[i], row_counts[i]);
        if (positions[i] + row_counts[i] > topk and proj.scores == null) return error.MissingIndices;
        req_offs[i] = total_rows;
        total_rows += row_counts[i];
        picks_out[i] = null;
    }
    errdefer for (picks_out) |*p| {
        if (p.*) |a| api.free(a);
        p.* = null;
    };
    try mlp.check(kv_meta, .int32, &.{total_rows * 2});
    try quantizeBatch(proj.kn, row_off, total_rows, caches, kv_meta);

    var n_cand: usize = 0;
    var cand_rows: c_int = 0;
    var max_n: c_int = 0;
    var sum_area: usize = 0;
    var is_cand: [batch_wave]bool = @splat(false);
    for (0..caches.len) |i| {
        const p0 = positions[i];
        const t = row_counts[i];
        if (p0 + t > topk and t < 8 and p0 >= topk - 1) {
            const w = scoreWidth(p0, t);
            if (w <= std.math.maxInt(c_int) / 32) {
                is_cand[i] = true;
                n_cand += 1;
                cand_rows += t;
                max_n = @max(max_n, w);
                sum_area += @as(usize, @intCast(t)) * @as(usize, @intCast(w));
            }
        }
    }
    const batch_area: usize = @as(usize, @intCast(cand_rows)) * @as(usize, @intCast(max_n));
    // Bound padded scratch and compute on mixed-context waves (e.g. 128k + 4k) to <= 2x serial sum.
    const use_batch_score = n_cand >= 2 and batch_area <= max_score_floats and batch_area <= sum_area * 2;
    if (use_batch_score) {
        const sc = proj.scores.?;
        const n_heads = api.getShape(sc.weights)[1];
        const allocator = std.heap.c_allocator;
        const meta_len = 4 + @as(usize, @intCast(cand_rows)) * 4;
        const meta_buf = try allocator.alloc(i32, meta_len);
        defer allocator.free(meta_buf);
        meta_buf[0] = max_n;
        meta_buf[1] = 0;
        meta_buf[2] = 0;
        meta_buf[3] = 0;
        var b_row: usize = 0;
        var cand_off: [batch_wave]usize = undefined;
        for (0..caches.len) |i| {
            if (!is_cand[i]) continue;
            cand_off[i] = b_row;
            const p0 = positions[i];
            const t = row_counts[i];
            for (0..@intCast(t)) |r| {
                const base = 4 + b_row * 4;
                meta_buf[base + 0] = @intCast(i);
                meta_buf[base + 1] = p0 + @as(c_int, @intCast(r)) + 1;
                meta_buf[base + 2] = row_off + req_offs[i] + @as(c_int, @intCast(r));
                meta_buf[base + 3] = 0;
                b_row += 1;
            }
        }
        const meta_arr = try api.newData(meta_buf.ptr, &.{@intCast(meta_len)}, .int32);
        defer api.free(meta_arr);
        var inputs: [11]A = undefined;
        inputs[0] = sc.fq;
        for (0..batch_wave) |i| inputs[1 + i] = caches[@min(i, caches.len - 1)];
        inputs[9] = sc.weights;
        inputs[10] = meta_arr;
        const wscale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(@as(u32, @intCast(n_heads)) * 128)));
        var cfg: api.KernelConfig = .{
            .grid = .{ @divTrunc(max_n + 7, 8) * 32, cand_rows, 1 },
            .group = .{ 32, 1, 1 },
        };
        try cfg.addOutput(&.{ cand_rows, max_n }, .float32);
        try cfg.addTemplate("N_HEADS", .{ .int = n_heads });
        try cfg.addTemplate("WSCALE", .{ .int = @bitCast(wscale) });
        const scores_all = try api.launch1(try mlp.kernel(specs[6]), &inputs, &cfg);
        defer api.free(scores_all);
        const picks_all = try sparse.topkIndicesWith(s, scores_all, topk, waveBatchLoad(load, use_batch_score, is_cand[0..caches.len], positions, row_counts));
        defer api.free(picks_all);
        const view = @import("mistral5_model.zig").rows;
        for (0..caches.len) |i| {
            if (!is_cand[i]) continue;
            picks_out[i] = try view(picks_all, cand_off[i], cand_off[i] + @as(usize, @intCast(row_counts[i])));
        }
    }
    for (0..caches.len) |i| {
        if (use_batch_score and is_cand[i]) continue;
        if (positions[i] + row_counts[i] <= topk) continue;
        picks_out[i] = try selectScoresForSlot(s, proj, row_off + req_offs[i], row_counts[i], caches[i], positions[i], .shared);
    }
}

/// The batched wave top-k is solo only when it is the wave's sole top-k launch: any sparse fallback slot queues another.
fn waveBatchLoad(load: TopkLoad, use_batch_score: bool, is_cand: []const bool, positions: []const c_int, row_counts: []const c_int) TopkLoad {
    if (load == .shared or !use_batch_score) return .shared;
    for (is_cand, positions, row_counts) |c, p0, t| {
        if (!c and p0 + t > topk) return .shared;
    }
    return .solo;
}

pub fn selectFromBatch(s: api.Stream, proj: *const BatchProj, row_off: c_int, rows: c_int, cache: A, p0: c_int, load: TopkLoad) !?A {
    const t = rows;
    try capacity(cache, 132, p0, t);
    const n = p0 + t;
    if (n > topk and proj.scores == null) return error.MissingIndices;
    const start = try api.newData(&p0, &.{1}, .int32);
    defer api.free(start);
    try quantizeSlice(proj.kn, row_off, t, cache, start);
    if (n <= topk) return null;
    return try selectScoresForSlot(s, proj, row_off, t, cache, p0, load);
}

const q_tile: c_int = 512;
const max_score_floats: usize = 8 * 1024 * 1024; // 32 MiB of f32 scores per tile

/// Dynamic Q-row tile keeping transient `[tile, n] f32` scores <= 32 MiB and aligned to the MMA Q-tile.
pub fn scoreQTile(n: c_int) c_int {
    const width: usize = @intCast(@max(n, 1));
    const raw: c_int = @intCast(@min(@as(usize, @intCast(q_tile)), max_score_floats / width));
    if (raw >= 64) return raw & ~@as(c_int, 63);
    if (raw >= 32) return 32;
    if (raw >= 16) return 16;
    return @max(1, raw);
}

const ScoreTiles = struct {
    width: c_int,
    short_tail: c_int = 0,

    fn count(self: ScoreTiles, rows: c_int) usize {
        const full: usize = @intCast(@divTrunc(rows - 1, self.width) + 1);
        return full + @as(usize, @intFromBool(self.short_tail != 0));
    }

    fn next(self: ScoreTiles, remaining: c_int) c_int {
        if (remaining == self.width) return self.width - self.short_tail;
        return @min(self.width, remaining);
    }
};

fn scoreTiles(n: c_int, t: c_int, heads: c_int, nax: bool) ScoreTiles {
    const width = scoreQTile(n);
    // The G17 scorer always executes 16 rows. For wide Flash prefill the existing
    // DSA scratch bill includes t*t floats, enough for 16 rows through 1 Mi keys.
    if (width >= 16 or n > 1048576 or t < 4096 or @rem(t, 16) != 0 or heads != 8 or !nax)
        return .{ .width = width };
    // A final 1..7 rows used the scalar scorer. Split the last group to preserve
    // that boundary, leaving at least 9 MMA rows before the scalar tail.
    const last = @rem(t, width);
    return .{ .width = 16, .short_tail = if (last < 8) last else 0 };
}

fn scoreWidth(p0: c_int, t: c_int) c_int {
    // The short-row top-k path only writes n picks. Include masked columns for every -1.
    return @max(topk, p0 + t);
}

fn scoreGrid(t: c_int, n: c_int) [3]c_int {
    return scoreGridFor(t, n, true);
}

fn scoreGridFor(t: c_int, n: c_int, is_nax: bool) [3]c_int {
    if (t < 8) return .{ @divTrunc(n + 7, 8) * 32, @divTrunc(t + 3, 4), 1 };
    return if (is_nax)
        .{ @divTrunc(n + 31, 32) * 128, @divTrunc(t + 15, 16), 1 }
    else
        .{ @divTrunc(n + 31, 32) * 256, @divTrunc(t + 63, 64), 1 };
}

fn selectTile(s: api.Stream, fq: A, cache: A, weights: A, start: A, p0: c_int, t: c_int, n_heads: c_int, load: TopkLoad) !A {
    const n = scoreWidth(p0, t);
    const mma = t >= 8;
    const is_nax = mma and @import("sushi_device").current().has(.matrix_g17);
    const group_x: c_int = if (!mma) 32 else if (is_nax) 128 else 256;
    var cfg: api.KernelConfig = .{ .grid = scoreGridFor(t, n, is_nax), .group = .{ group_x, 1, 1 } };
    const kernel = if (!mma)
        try mlp.kernel(specs[2])
    else if (is_nax)
        try mlp.kernel(specs[4])
    else
        try mlp.kernel(specs[3]);
    const wscale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(@as(u32, @intCast(n_heads)) * 128)));
    try cfg.addOutput(&.{ t, n }, .float32);
    try cfg.addTemplate("N_HEADS", .{ .int = n_heads });
    try cfg.addTemplate("WSCALE", .{ .int = @bitCast(wscale) });
    const scores = blk: {
        const rep = rep_stage.enter(.dsa_index);
        defer rep.end();
        break :blk try api.launch1(kernel, &.{ fq, cache, weights, start }, &cfg);
    };
    defer api.free(scores);
    if (p0 < topk - 1) {
        const lens = try api.arange(@floatFromInt(p0 + 1), @floatFromInt(p0 + t + 1), 1, .int32);
        defer api.free(lens);
        return try sparse.topkIndicesBelow(s, scores, @intCast(t), topk, lens);
    }
    return try sparse.topkIndicesWith(s, scores, topk, load);
}

pub const Block = extern struct { data: [128]u8, scale: f32 };
pub fn encode(x: f32) u8 {
    const bits: u32 = @bitCast(x);
    const b = bits & 0x7fffffff;
    const sign: u8 = @intCast((bits >> 24) & 128);
    if (b > 0x7f800000) return sign | 127;
    if (b < 121 << 23) {
        const rounded: u32 = @bitCast(@abs(x) + @as(f32, 16384));
        return sign | @as(u8, @truncate(rounded));
    }
    return sign | @as(u8, @intCast(@min(126, ((b + 0x7ffff + ((b >> 20) & 1)) >> 20) - 960)));
}
pub fn decode(x: u8) f32 {
    const m: u32 = x & 127;
    if (m == 127) return std.math.nan(f32);
    const a: f32 = if (m < 8) @as(f32, @floatFromInt(m)) / 512 else @bitCast((m + 960) << 20);
    return if (x & 128 != 0) -a else a;
}
pub fn quantRef(x: *const [128]f32, floor: f32) Block {
    var peak = floor;
    for (x) |v| peak = @max(peak, @abs(mlp.bf(v)));
    const bits: u32 = @bitCast(peak / 448);
    const scale: f32 = @bitCast((bits + 0x7fffff) & 0x7f800000);
    var r: Block = .{ .data = undefined, .scale = scale };
    for (x, &r.data) |v, *b| b.* = if (scale == 0) 0 else encode(mlp.bf(v) / scale);
    return r;
}
pub fn normRef(x: []const f32, w: []const f32, b: []const f32, out: []f32) void {
    const n: f32 = @floatFromInt(x.len);
    var mean: f32 = 0;
    for (x) |v| mean += mlp.bf(v);
    mean /= n;
    var sq: f32 = 0;
    for (x) |v| {
        const d = mlp.bf(v) - mean;
        sq += d * d;
    }
    const inv = 1 / @sqrt(sq / n + 1e-6);
    for (x, w, b, out) |v, g, z, *o| o.* = mlp.bf((mlp.bf(v) - mean) * inv * mlp.bf(g) + mlp.bf(z));
}
pub fn scoreRef(q: []const Block, k: *const Block, w: []const f32) f32 {
    std.debug.assert(q.len == w.len and q.len > 0);
    const wscale = 1 / @sqrt(@as(f32, @floatFromInt(128 * q.len)));
    var sum: f32 = 0;
    for (q, w) |*h, a| {
        var dot: f32 = 0;
        for (h.data, k.data) |u, v| dot += decode(u) * decode(v);
        sum += mlp.bf(a) * h.scale * wscale * @max(dot, 0);
    }
    return sum * k.scale;
}
pub fn selectRef(scores: []const f32, visible: usize, out: *[topk]i32) usize {
    const count = @min(visible, topk);
    for (0..count) |i| out[i] = @intCast(i);
    for (count..visible) |i| {
        var worst: usize = 0;
        for (1..count) |j| if (scores[@intCast(out[j])] <= scores[@intCast(out[worst])]) {
            worst = j;
        };
        if (scores[i] > scores[@intCast(out[worst])]) {
            std.mem.copyForwards(i32, out[worst .. count - 1], out[worst + 1 ..]);
            out[count - 1] = @intCast(i);
        }
    }
    return count;
}

test "mistral5 index signed head weights and causal topk (Nano 4h & Flash 8h)" {
    var x: [128]f32 = @splat(0);
    x[0] = 1;
    var q4: [4]Block = @splat(quantRef(&x, 1e-10));
    x[0] = -1;
    q4[1] = quantRef(&x, 1e-10);
    try std.testing.expectApproxEqAbs(@as(f32, -0.044194174), scoreRef(&q4, &q4[0], &.{ 1, 10, -2, 0 }), 1e-7);
    var q8: [8]Block = @splat(q4[0]);
    q8[1] = q4[1];
    try std.testing.expectApproxEqAbs(@as(f32, -0.03125), scoreRef(&q8, &q8[0], &.{ 1, 10, -2, 0, 0, 0, 0, 0 }), 1e-7);
    var scores: [2049]f32 = @splat(-1);
    scores[2048] = 1;
    var ids: [2048]i32 = undefined;
    try std.testing.expectEqual(2048, selectRef(&scores, 2048, &ids));
    try std.testing.expectEqual(2047, ids[2047]);
    _ = selectRef(&scores, 2049, &ids);
    try std.testing.expectEqual(2046, ids[2046]);
    try std.testing.expectEqual(2048, ids[2047]);
    var y: [2]f32 = undefined;
    normRef(&.{ 1, 3 }, &.{ 2, 3 }, &.{ 1, 2 }, &y);
    try std.testing.expectEqualSlices(f32, &.{ -1, 5 }, &y);
}

test "mistral5 E4M3fn round-to-even, finite saturation and NaN" {
    try std.testing.expectEqual(0x38, encode(1.0625));
    try std.testing.expectEqual(0x3a, encode(1.1875));
    try std.testing.expectEqual(2, encode(0x1.8p-9));
    try std.testing.expectEqual(0xfe, encode(-512));
    try std.testing.expect(std.math.isNan(decode(0x7f)));
    try std.testing.expectEqual(0x7f, encode(std.math.nan(f32)));
    const zeros: [128]f32 = @splat(0);
    try std.testing.expectEqual(@as(f32, 0x1p-42), quantRef(&zeros, 1e-10).scale);
}

test "mistral5 index finite E4M3 staging preserves every bit through half" {
    for (0..256) |i| {
        if (i & 127 == 127) continue;
        const x = decode(@intCast(i));
        const bits: u16 = @intCast(((i & 127) << 7) | ((i & 128) << 8));
        const raw: f16 = @bitCast(bits);
        try std.testing.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(@as(f32, raw) * 256)));
        const staged: f16 = @floatCast(x);
        try std.testing.expectEqual(@as(u32, @bitCast(x)), @as(u32, @bitCast(@as(f32, staged))));
    }
}

test "mistral5 index causal tile widths and partial MMA groups" {
    try std.testing.expectEqual(topk, scoreWidth(0, 512));
    try std.testing.expectEqual(32768, scoreWidth(32256, 512));
    try std.testing.expectEqual(512, q_tile);
    try std.testing.expectEqual(512, scoreQTile(16384));
    try std.testing.expectEqual(256, scoreQTile(32768));
    try std.testing.expectEqual(128, scoreQTile(65536));
    try std.testing.expectEqual(64, scoreQTile(92000));
    try std.testing.expectEqual(32, scoreQTile(200000));
    try std.testing.expectEqualDeep([3]c_int{ 65 * 128, 2, 1 }, scoreGrid(17, 2049));
    try std.testing.expectEqualDeep([3]c_int{ 64 * 128, 1, 1 }, scoreGrid(8, 2048));
    try std.testing.expectEqualDeep([3]c_int{ 65 * 256, 1, 1 }, scoreGridFor(64, 2049, false));
    try std.testing.expectEqualDeep([3]c_int{ 64 * 256, 2, 1 }, scoreGridFor(65, 2048, false));
    try std.testing.expectEqualDeep([3]c_int{ 256 * 32, 1, 1 }, scoreGrid(4, 2048));
    try std.testing.expectEqualDeep([3]c_int{ 257 * 32, 2, 1 }, scoreGrid(7, 2049));
}

test "mistral5_index wave batch top-k is solo only when no fallback top-k shares the wave" {
    const all_cand = [_]bool{ true, true, true };
    const cand = [_]bool{ true, true, false };
    const pos = [_]c_int{ topk + 1, topk + 1, topk + 1 };
    const rc = [_]c_int{ 4, 4, 8 };
    try std.testing.expectEqual(TopkLoad.solo, waveBatchLoad(.solo, true, &all_cand, &pos, &rc));
    try std.testing.expectEqual(TopkLoad.shared, waveBatchLoad(.shared, true, &all_cand, &pos, &rc));
    try std.testing.expectEqual(TopkLoad.shared, waveBatchLoad(.solo, true, &cand, &pos, &rc));
    const dense_pos = [_]c_int{ topk + 1, topk + 1, 1 };
    const dense_rc = [_]c_int{ 4, 4, 1 };
    try std.testing.expectEqual(TopkLoad.solo, waveBatchLoad(.solo, true, &cand, &dense_pos, &dense_rc));
    try std.testing.expectEqual(TopkLoad.shared, waveBatchLoad(.solo, false, &all_cand, &pos, &rc));
    // Partial wave (< batch_wave): fixed [batch_wave]bool buffer must be sliced to active count.
    var full_cand: [batch_wave]bool = @splat(false);
    full_cand[0] = true;
    full_cand[1] = true;
    try std.testing.expectEqual(TopkLoad.solo, waveBatchLoad(.solo, true, full_cand[0..2], pos[0..2], rc[0..2]));
}

test "mistral5_index joined projections match serial dense, crossing and decode slots" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();
    var o: @import("../tensor_ops.zig").Ops = .{ .s = s };
    defer o.deinit();
    const rows = @import("mistral5_model.zig").rows;
    var data: [512 * 128]f32 = undefined;
    var rng = std.Random.DefaultPrng.init(17);
    for (&data) |*v| v.* = rng.random().float(f32) - 0.5;
    const raw = try o.own(try api.newData(&data, &.{ 512, 128 }, .float32));
    const matrix = try o.own(try api.astype(raw, .bfloat16));
    const x = try o.own(try rows(matrix, 130, 136));
    const scale = try o.own(try api.reshape(try o.own(try rows(matrix, 129, 130)), &.{128}));
    const n: Norm = .{ .w = scale, .bias = try o.own(try api.zeros(&.{128}, .bfloat16)) };
    const w: Weights = .{
        .wk = try o.own(try rows(matrix, 0, 128)),
        .wq_b = .{ .weight = matrix },
        .weights_proj = try o.own(try rows(matrix, 140, 144)),
        .q_input_norm = n,
        .k_norm = n,
    };
    var dense = try projectBatch(s, x, w, 1e-5, false);
    defer dense.deinit();
    try std.testing.expect(dense.scores == null);
    var batch = try projectBatch(s, x, w, 1e-5, true);
    defer batch.deinit();
    var prefix: [topk + 4]Block = undefined;
    for (&prefix, 0..) |*block, i| block.* = quantRef(data[i..][0..128], 1e-6);
    var off: c_int = 0;
    for ([_]c_int{ 2, 3, 1 }, [_]c_int{ topk - 2, topk - 2, topk + 3 }) |t, pos| {
        const a = try api.newData(&prefix, &.{ prefix.len, 132 }, .uint8);
        defer api.free(a);
        const b = try api.newData(&prefix, &.{ prefix.len, 132 }, .uint8);
        defer api.free(b);
        const slot = try rows(x, @intCast(off), @intCast(off + t));
        defer api.free(slot);
        const expected = try forwardWithEps(s, slot, w, a, pos, 1e-5);
        defer if (expected) |ids| api.free(ids);
        const actual = try selectFromBatch(s, &batch, off, t, b, pos, .solo);
        defer if (actual) |ids| api.free(ids);
        const prime = try api.newData(&prefix, &.{ prefix.len, 132 }, .uint8);
        defer api.free(prime);
        var keys_only = w;
        keys_only.weights_proj = scale;
        try writeIndexKeys(s, slot, keys_only, prime, pos, 1e-5);
        try std.testing.expectEqualSlices(u8, try api.data(u8, a), try api.data(u8, prime));
        try std.testing.expectEqualSlices(u8, try api.data(u8, a), try api.data(u8, b));
        if (pos + t <= topk) {
            try std.testing.expect(expected == null and actual == null);
        } else {
            try std.testing.expectEqualSlices(i32, try api.data(i32, expected.?), try api.data(i32, actual.?));
        }
        off += t;
    }

    // Direct selectWave parity across partial wave (4 < 8): dense + crossing + two heterogeneous sparse slots.
    const w_rc = [_]c_int{ 1, 2, 1, 2 };
    const w_pos = [_]c_int{ topk - 3, topk - 2, topk + 1, topk + 2 };
    var c_ser: [4]A = undefined;
    var c_wav: [4]A = undefined;
    var n_c: usize = 0;
    defer for (0..n_c) |ci| {
        api.free(c_ser[ci]);
        api.free(c_wav[ci]);
    };
    for (0..4) |ci| {
        c_ser[ci] = try api.newData(&prefix, &.{ prefix.len, 132 }, .uint8);
        c_wav[ci] = try api.newData(&prefix, &.{ prefix.len, 132 }, .uint8);
        n_c += 1;
    }
    var kv_meta_buf: [6 * 2]i32 = undefined;
    var w_off: usize = 0;
    for (0..4) |ci| {
        for (0..@intCast(w_rc[ci])) |r| {
            kv_meta_buf[w_off * 2 + 0] = @intCast(ci);
            kv_meta_buf[w_off * 2 + 1] = w_pos[ci] + @as(c_int, @intCast(r));
            w_off += 1;
        }
    }
    const kv_meta = try api.newData(&kv_meta_buf, &.{@intCast(kv_meta_buf.len)}, .int32);
    defer api.free(kv_meta);
    var wave_picks: [4]?A = .{ null, null, null, null };
    defer for (wave_picks) |p| if (p) |a| api.free(a);
    try selectWave(s, &batch, 0, &c_wav, &w_pos, &w_rc, kv_meta, &wave_picks, .solo);

    var s_off: c_int = 0;
    for (0..4) |ci| {
        const ser_pick = try selectFromBatch(s, &batch, s_off, w_rc[ci], c_ser[ci], w_pos[ci], .solo);
        defer if (ser_pick) |a| api.free(a);
        try std.testing.expectEqualSlices(u8, try api.data(u8, c_ser[ci]), try api.data(u8, c_wav[ci]));
        if (w_pos[ci] + w_rc[ci] <= topk) {
            try std.testing.expect(ser_pick == null and wave_picks[ci] == null);
        } else {
            try std.testing.expectEqualSlices(i32, try api.data(i32, ser_pick.?), try api.data(i32, wave_picks[ci].?));
        }
        s_off += w_rc[ci];
    }
}

test "mistral5_index score_nax matches scoreRef across heads and partial key tiles" {
    try api.requireGpu();
    if (!@import("sushi_device").current().has(.matrix_g17)) return error.SkipZigTest;
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const scope = api.enter(api.stream());
    defer scope.end();
    var rng = std.Random.DefaultPrng.init(42);
    const rand = rng.random();
    const max_keys: usize = 2049;
    const max_rows: usize = 17;
    const max_heads: usize = 8;
    var key_blocks: [max_keys]Block = undefined;
    var tmp: [128]f32 = undefined;
    for (&key_blocks) |*b| {
        for (&tmp) |*v| v.* = (rand.float(f32) - 0.5) * 2.0;
        b.* = quantRef(&tmp, 1e-6);
    }
    var q_blocks: [max_rows * max_heads]Block = undefined;
    for (&q_blocks) |*b| {
        for (&tmp) |*v| v.* = (rand.float(f32) - 0.5) * 2.0;
        b.* = quantRef(&tmp, 1e-6);
    }
    var w_bits: [max_rows * max_heads]u16 = undefined;
    for (&w_bits) |*w| {
        const val: f32 = (rand.float(f32) - 0.3) * 4.0;
        w.* = @truncate(@as(u32, @bitCast(mlp.bf(val))) >> 16);
    }
    const keys = try api.newData(&key_blocks, &.{ max_keys, 132 }, .uint8);
    defer api.free(keys);
    const nax_kernel = try mlp.kernel(specs[4]);
    inline for (.{ 4, 8 }) |n_heads| {
        inline for (.{ 8, 17 }) |t| {
            const p0: c_int = max_keys - t;
            const n = scoreWidth(p0, t);
            const q_count = t * n_heads;
            const q = try api.newData(q_blocks[0..q_count], &.{ q_count, 132 }, .uint8);
            defer api.free(q);
            const weights = try api.newData(w_bits[0..q_count], &.{ t, n_heads }, .bfloat16);
            defer api.free(weights);
            const start = try api.newData(&p0, &.{1}, .int32);
            defer api.free(start);
            const wscale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(n_heads * 128)));
            var cfg: api.KernelConfig = .{ .grid = scoreGridFor(t, n, true), .group = .{ 128, 1, 1 } };
            try cfg.addOutput(&.{ t, n }, .float32);
            try cfg.addTemplate("N_HEADS", .{ .int = n_heads });
            try cfg.addTemplate("WSCALE", .{ .int = @bitCast(wscale) });
            const out = try api.launch1(nax_kernel, &.{ q, keys, weights, start }, &cfg);
            defer api.free(out);
            const got = try api.data(f32, out);
            var w_f32: [n_heads]f32 = undefined;
            for (0..t) |row| {
                for (0..n_heads) |h| w_f32[h] = @bitCast(@as(u32, w_bits[row * n_heads + h]) << 16);
                const causal_end: usize = @intCast(p0 + @as(c_int, @intCast(row)));
                for (0..@intCast(n)) |col| {
                    const actual = got[row * @as(usize, @intCast(n)) + col];
                    if (col > causal_end) {
                        try std.testing.expect(actual == -std.math.inf(f32));
                    } else {
                        const expected = scoreRef(q_blocks[row * n_heads ..][0..n_heads], &key_blocks[col], &w_f32);
                        const tol = @max(@as(f32, 1e-4), @abs(expected) * 1e-3);
                        try std.testing.expectApproxEqAbs(expected, actual, tol);
                    }
                }
            }
        }
    }
}

test "mistral5 index fills billed G17 Flash tiles without changing scalar tails" {
    const equal = std.testing.expectEqual;
    const rows = 4096;
    const end = 1048576;
    for (8..16) |w| {
        const n: c_int = @intCast(max_score_floats / w);
        const old = scoreQTile(n);
        try equal(@as(c_int, @intCast(w)), old);
        const plan = scoreTiles(n, rows, 8, true);
        try equal(16, plan.width);
        try std.testing.expect(plan.width * n <= rows * rows);
        var left: c_int = rows;
        var count: usize = 0;
        while (left > 0) {
            const chunk = plan.next(left);
            try std.testing.expect(chunk > 0 and chunk <= left and chunk <= plan.width);
            // Only the same short final rows may take the scalar scorer.
            if (chunk < 8) try equal(left, chunk);
            if (chunk == left) {
                const old_last = @rem(rows, old);
                try equal(if (old_last < 8) old_last else 0, if (chunk < 8) chunk else 0);
            }
            left -= chunk;
            count += 1;
        }
        try equal(plan.count(rows), count);
    }
    try equal(8, scoreTiles(end, 2048, 8, true).width);
    try equal(8, scoreTiles(end, rows + 1, 8, true).width);
    try equal(8, scoreTiles(end, rows, 4, true).width);
    try equal(8, scoreTiles(end, rows, 8, false).width);
    try equal(7, scoreTiles(end + 1, rows, 8, true).width);
    try equal(128, scoreTiles(65536, rows, 8, true).width);
}

test "mistral5 index scoreTiles invariants across n, t, head counts, and NAX boundaries" {
    const equal = std.testing.expectEqual;
    const ns = [_]c_int{
        1,       2048,    16384,   65536,   524287, 524288, 524289,
        559240,  559241,  599186,  645277,  699050, 699051, 762600,
        762601,  838860,  838861,  932067,  932068, 932083, 1048575,
        1048576, 1048577, 1500000, 2000000,
    };
    const ts = [_]c_int{ 1, 7, 8, 15, 16, 17, 512, 2048, 4080, 4095, 4096, 4097, 4112, 8192, 16384 };
    for (ns) |n| {
        const old = scoreQTile(n);
        for (ts) |t| {
            for ([_]c_int{ 1, 4, 8 }) |heads| {
                for ([_]bool{ false, true }) |nax| {
                    const plan = scoreTiles(n, t, heads, nax);
                    const expect_wide = old < 16 and n <= 1048576 and t >= 4096 and @rem(t, 16) == 0 and heads == 8 and nax;
                    if (expect_wide) {
                        try equal(@as(c_int, 16), plan.width);
                        const old_last = @rem(t, old);
                        try equal(if (old_last < 8) old_last else 0, plan.short_tail);
                        try std.testing.expect(@as(i64, plan.width) * @as(i64, n) <= @as(i64, t) * @as(i64, t));
                    } else {
                        try equal(old, plan.width);
                        try equal(@as(c_int, 0), plan.short_tail);
                    }
                    // Early-return `if (t <= tile)` in selectScoresForSlot can never bypass a nonzero short_tail.
                    if (t <= plan.width) try equal(@as(c_int, 0), plan.short_tail);

                    var row: c_int = 0;
                    var count: usize = 0;
                    while (row < t) {
                        const rem = t - row;
                        const chunk = plan.next(rem);
                        try std.testing.expect(chunk > 0 and chunk <= rem and chunk <= plan.width);
                        if (expect_wide) {
                            try std.testing.expect(chunk <= 16);
                            if (chunk < 8) {
                                try equal(rem, chunk);
                                try equal(plan.short_tail, chunk);
                            } else if (chunk == rem) {
                                try equal(@as(c_int, 0), plan.short_tail);
                            }
                        }
                        row += chunk;
                        count += 1;
                    }
                    try equal(t, row);
                    try equal(plan.count(t), count);
                }
            }
        }
    }
}

test "mistral5 index G17 full tile and split top-k preserve both eight-row selections" {
    try api.requireGpu();
    if (!@import("sushi_device").current().has(.matrix_g17)) return error.SkipZigTest;
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();
    // Partial key tile above the 9 -> 8 row boundary. Two stock launches use
    // unsplit top-k, the combined launch merges four chunks per causal row.
    const n = 932083;
    const heads = 8;
    const p0: c_int = n - 16;
    var rng = std.Random.DefaultPrng.init(611);
    var seeds: [257]Block = undefined;
    var row: [128]f32 = undefined;
    for (&seeds) |*b| {
        for (&row) |*v| v.* = rng.random().float(f32) - 0.5;
        b.* = quantRef(&row, 1e-6);
    }
    const keys = blk: {
        const data = try std.testing.allocator.alloc(Block, n);
        defer std.testing.allocator.free(data);
        for (data, 0..) |*b, i| {
            b.* = seeds[i % seeds.len];
            b.scale *= @floatFromInt(1 + i / (2 * seeds.len));
        }
        break :blk try api.newData(data.ptr, &.{ n, 132 }, .uint8);
    };
    defer api.free(keys);
    var bits: [16 * heads]u16 = undefined;
    for (&bits) |*w| w.* = @truncate(@as(u32, @bitCast(rng.random().float(f32) - 0.3)) >> 16);
    var expected: [16 * topk]i32 = undefined;
    for ([_]c_int{ 8, 8, 16 }, [_]usize{ 0, 8, 0 }) |t, off| {
        const start_pos = p0 + @as(c_int, @intCast(off));
        const start = try api.newData(&start_pos, &.{1}, .int32);
        defer api.free(start);
        const fq = try api.newData(&seeds[off * heads], &.{ t * heads, 132 }, .uint8);
        defer api.free(fq);
        const weights = try api.newData(&bits[off * heads], &.{ t, heads }, .bfloat16);
        defer api.free(weights);
        const picked = try selectTile(s, fq, keys, weights, start, start_pos, t, heads, .shared);
        defer api.free(picked);
        const ids = try api.data(i32, picked);
        if (t == 8) {
            @memcpy(expected[off * topk ..][0 .. 8 * topk], ids);
        } else {
            try std.testing.expectEqualSlices(i32, &expected, ids);
        }
    }
}
