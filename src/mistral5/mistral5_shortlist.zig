//! Draft-only H128 shortlist. Each strided bucket contributes one rerank candidate.
//! The coarse2 metallib entry points consume one weight sign bit and two activation planes.
const std = @import("std");
const mlp = @import("mistral5_mlp.zig");
const api = @import("../tensor/api.zig");
const A = api.Arr;
const msl = @import("msl.zig").shortlist;
const fast6 = @import("../fast6_dense.zig");
const scalar = msl.scalar;
const build_g1 = msl.build_g1;
const build_bf16 = msl.build_bf16;
const bf16_rerank = msl.bf16_rerank;
pub const specs = msl.specs;

pub const max_slots = 8;
const buckets = 1024;

// Limit collisions to two rows per bucket on small heads for >99% recall. Rerank uses four SIMD groups.
fn candidateCount(v: c_int) c_int {
    if (v <= 0) return 0;
    if (v > 4 * buckets) return buckets;
    return @max(buckets, 4 * @divTrunc(v + 7, 8));
}

pub const Pick = struct { id: u32, conf: f32 };
pub const DevicePick = struct {
    id: A,
    conf: A,

    pub fn deinit(self: DevicePick) void {
        api.free(self.id);
        api.free(self.conf);
    }
};

const Model = @import("mistral5_model.zig").Model;
const fast8 = @import("../fast8_dense.zig");
var full: ?bool = null;

// Model storage owns both allocations so a reloaded weight cannot hit a stale handle.
fn coarse(m: *Model, d: c_int, v: c_int) !?[2]A {
    const o = m.weights.output;
    const store = &m.storage;
    var buf: [64]u8 = undefined;
    const key = try std.fmt.bufPrint(&buf, "\x00draft.{x}.q", .{@intFromPtr(o.weight.ctx)});
    const scale_key = key[0 .. key.len - 2];
    if (store.get(key)) |q| return .{ q, store.get(scale_key) orelse return error.InvalidFast8Weight };
    const core = api.core_mod;
    // Scratch recorded in a plan cannot escape into persistent storage.
    if (core.planActive() or core.poolGate() != .open) return null;
    if (core.poolLimit()) |limit| {
        const bytes = @as(u64, @intCast(v)) * (@as(u64, @intCast(d)) / 8 + 2);
        if (bytes > limit -| (core.poolTotal() -| core.poolFree())) return null;
    }
    try store.map.ensureUnusedCapacity(2);
    const k = try store.allocator.dupe(u8, key);
    errdefer store.allocator.free(k);
    const sk = try store.allocator.dupe(u8, scale_key);
    errdefer store.allocator.free(sk);
    var cfg: api.KernelConfig = .{ .grid = .{ 32 * v, 1, 1 }, .group = .{ 32, 1, 1 } };
    try cfg.addOutput(&.{ v, @divExact(d, 32) }, .uint32);
    try cfg.addOutput(&.{v}, .float16);
    const pair = switch (o.mode) {
        .fast6_g1 => blk: {
            try cfg.addTemplate("G", .{ .int = @divExact(d, 128) });
            break :blk try api.launch2(try mlp.kernel(build_g1), &.{ o.weight, o.scales }, &cfg);
        },
        .bf16 => try api.launch2(try mlp.kernel(build_bf16), &.{o.weight}, &cfg),
        else => try api.launch2(try mlp.kernel(scalar[0]), &.{ o.weight, o.scales }, &cfg),
    };
    store.map.putAssumeCapacityNoClobber(k, pair[0]);
    store.map.putAssumeCapacityNoClobber(sk, pair[1]);
    return pair;
}

fn pickLaunch(scores: A, ids: ?A) !DevicePick {
    var cfg: api.KernelConfig = .{ .grid = .{ 256, 1, 1 }, .group = .{ 256, 1, 1 } };
    try cfg.addOutput(&.{1}, .uint32);
    try cfg.addOutput(&.{1}, .float32);
    try cfg.addTemplate("MAPPED", .{ .boolean = ids != null });
    const dummy = if (ids == null) try api.newData(&@as(u32, 0), &.{1}, .uint32) else api.none;
    defer api.free(dummy);
    const result = try api.launch2(try mlp.kernel(specs[3]), &.{ scores, ids orelse dummy }, &cfg);
    return .{ .id = result[0], .conf = result[1] };
}

// Confidence is normalized over candidates only. Target verification still uses every row.
fn pick(scores: A, ids: ?A, vocab: u32) !Pick {
    return readPick(try pickLaunch(scores, ids), vocab);
}

fn readPick(dp: DevicePick, vocab: u32) !Pick {
    defer dp.deinit();
    try api.evalAll(&.{ dp.id, dp.conf });
    return .{ .id = (try api.hostResult(u32, dp.id, vocab))[0], .conf = (try api.hostResult(f32, dp.conf, null))[0] };
}

pub fn coarseGeometry(v: u32, d: u32) bool {
    return v >= buckets and v <= std.math.maxInt(c_int) / 32 and d > 0 and d <= 8192 and d % 128 == 0;
}

pub fn supportsCoarse(mode: @FieldType(@import("mistral5_weights.zig").DenseLin, "mode"), v: c_int, d: c_int) bool {
    const codec = switch (mode) {
        .fast8, .fast6_g1 => true,
        .bf16 => bf16Coarse(),
        .mxfp8 => false,
    };
    return codec and v > 0 and d > 0 and coarseGeometry(@intCast(v), @intCast(d));
}

/// A BF16 head drafts through the shortlist only on GPUs without NAX.
pub fn bf16Coarse() bool {
    return !@import("sushi_device").current().has(.matrix_g17);
}

fn rerankDraft(m: *Model, x: A, ids: A, groups: c_int, n: c_int) !A {
    const o = m.weights.output;
    const shape: []const c_int = if (n == 1) &.{groups} else &.{ n, groups };
    if (o.mode == .bf16) {
        var cfg: api.KernelConfig = .{ .grid = .{ 32 * groups, n, 1 }, .group = .{ 128, 1, 1 } };
        try cfg.addOutput(shape, .float32);
        return api.launch1(try mlp.kernel(bf16_rerank), &.{ x, o.weight, ids }, &cfg);
    }
    if (o.mode == .fast6_g1) {
        const flat = try api.reshape(ids, &.{n * groups});
        defer api.free(flat);
        var cfg: api.KernelConfig = .{ .grid = .{ 128 * @divTrunc(groups + 15, 16), n, 1 }, .group = .{ 128, 1, 1 } };
        try cfg.addOutput(shape, .float32);
        try cfg.addTemplate("T", .{ .dtype = .float32 });
        try cfg.addTemplate("IT", .{ .dtype = .uint32 });
        return api.launch1(try mlp.kernel(fast6.g1_score_spec), &.{ x, o.weight, o.scales, flat }, &cfg);
    }
    var cfg: api.KernelConfig = .{ .grid = .{ 32 * groups, n, 1 }, .group = .{ 128, 1, 1 } };
    try cfg.addOutput(shape, .float32);
    const kernel = if (n == 1) try mlp.kernel(specs[2]) else try mlp.kernel(specs[5]);
    return api.launch1(kernel, &.{ x, o.weight, o.scales, ids }, &cfg);
}

/// Device-only single-row draft pick returning `[1] uint32` token id and `[1] float32` confidence
/// without calling `evalAll`, allowing multi-step single-CB indirect-dispatch chaining.
pub fn pickDraftDevice(m: *Model, h: A) !DevicePick {
    const o = m.weights.output;
    const v: c_int = @intCast(m.config.vocab_size);
    const d: c_int = @intCast(m.config.dim);
    const n = try mlp.rows(h, d);
    if (n != 1) return error.TensorShape;
    if (!o.hasLora() and supportsCoarse(o.mode, v, d) and !@import("../io_util.zig").diagEnvOnCached(&full, "SUSHI_LMHEAD_FULL")) {
        if (try coarse(m, d, v)) |pair| {
            const g1 = o.mode == .fast6_g1;
            const promoted = if (g1) try api.astype(h, .float32) else api.none;
            defer api.free(promoted);
            const x = try fast8.rotateA16Rows(m.s, if (g1) promoted else h, .zero);
            defer api.free(x);
            const rounded = if (g1) try api.astype(x, .bfloat16) else api.none;
            defer api.free(rounded);
            const query = if (g1) rounded else x;
            const groups = candidateCount(v);
            var cfg: api.KernelConfig = .{ .grid = .{ 128 * groups, 1, 1 }, .group = .{ 128, 1, 1 } };
            try cfg.addOutput(&.{groups}, .uint32);
            const ids = try api.launch1(try mlp.kernel(specs[1]), &.{ query, pair[0], pair[1] }, &cfg);
            defer api.free(ids);
            const scores = try rerankDraft(m, if (o.mode == .bf16) h else x, ids, groups, 1);
            defer api.free(scores);
            return pickLaunch(scores, ids);
        }
    }
    const logits = try m.lmHead(h);
    defer api.free(logits);
    const flat = try api.reshape(logits, &.{v});
    defer api.free(flat);
    return pickLaunch(flat, null);
}

pub fn pickDraft(m: *Model, h: A) !Pick {
    var out: [1]Pick = undefined;
    try pickDraftBatch(m, h, &out);
    return out[0];
}

fn coarseBatch(x: A, pair: [2]A, groups: c_int, n: c_int) !A {
    var cfg: api.KernelConfig = .{ .grid = .{ 128 * groups, 1, 1 }, .group = .{ 128, 1, 1 } };
    try cfg.addOutput(&.{ n, groups }, .uint32);
    try cfg.addTemplate("CAP", .{ .int = if (n <= 4) 4 else 8 });
    const d = api.getShape(x)[1];
    try cfg.addTemplate("WIDTH", .{ .int = if (d <= 3072) 24 else if (d <= 5632) 44 else 64 });
    return api.launch1(try mlp.kernel(specs[4]), &.{ x, pair[0], pair[1] }, &cfg);
}

fn pickRowsLaunch(scores: A, ids: ?A, n: c_int) !DevicePick {
    var cfg: api.KernelConfig = .{ .grid = .{ 256, n, 1 }, .group = .{ 256, 1, 1 } };
    try cfg.addOutput(&.{n}, .uint32);
    try cfg.addOutput(&.{n}, .float32);
    try cfg.addTemplate("MAPPED", .{ .boolean = ids != null });
    const dummy = if (ids == null) try api.newData(&@as(u32, 0), &.{1}, .uint32) else api.none;
    defer api.free(dummy);
    const result = try api.launch2(try mlp.kernel(specs[6]), &.{ scores, ids orelse dummy }, &cfg);
    return .{ .id = result[0], .conf = result[1] };
}

fn readPicks(dp: DevicePick, vocab: u32, out: []Pick) !void {
    defer dp.deinit();
    try api.evalAll(&.{ dp.id, dp.conf });
    const tokens = try api.hostResult(u32, dp.id, vocab);
    const conf = try api.hostResult(f32, dp.conf, null);
    if (tokens.len != out.len or conf.len != out.len) return error.TensorShape;
    for (out, tokens, conf) |*p, id, c| p.* = .{ .id = id, .conf = c };
}

fn pickRows(scores: A, ids: ?A, vocab: u32, out: []Pick) !void {
    return readPicks(try pickRowsLaunch(scores, ids, @intCast(out.len)), vocab, out);
}

/// Precompiles batched shortlist draft kernels (`coarse2_topk_batch` CAP=4/8,
/// `fast8_rerank_batch`, and `draft_pick_batch` MAPPED=true/false) on tiny dummy tensors
/// so multi-slot speculative drafting compiles zero pipelines after `seal(true)`.
pub fn warmBatchPipelines(
    s: api.Stream,
    mode: @FieldType(@import("mistral5_weights.zig").DenseLin, "mode"),
    vocab: u32,
    dim: u32,
) !void {
    if (vocab == 0) return;
    const scope = api.enter(s);
    defer scope.end();

    // Always warm `sushi_m5_draft_pick_batch` (MAPPED=false for full-head fallback, MAPPED=true for shortlist).
    {
        const scores = try api.zeros(&.{ 2, 4 }, .float32);
        defer api.free(scores);
        const ids = try api.zeros(&.{ 2, 4 }, .uint32);
        defer api.free(ids);
        var picks: [2]Pick = undefined;
        try pickRows(scores, null, vocab, &picks);
        try pickRows(scores, ids, vocab, &picks);
    }

    const v: c_int = std.math.cast(c_int, vocab) orelse return;
    const d: c_int = std.math.cast(c_int, dim) orelse return;
    if (!supportsCoarse(mode, v, d)) return;

    // Warm `sushi_m5_coarse2_topk_batch` for both CAP=4 (n=2) and CAP=8 (n=5) at the model's WIDTH bucket.
    {
        const v_dummy: c_int = 16;
        const groups: c_int = 4;
        const codes = try api.zeros(&.{ v_dummy, @divExact(d, 32) }, .uint32);
        defer api.free(codes);
        const scales = try api.zeros(&.{v_dummy}, .float16);
        defer api.free(scales);
        for ([_]c_int{ 2, 5 }) |n| {
            const x = try api.zeros(&.{ n, d }, .bfloat16);
            defer api.free(x);
            const ids = try coarseBatch(x, .{ codes, scales }, groups, n);
            defer api.free(ids);
            try api.evalAll(&.{ids});
        }
    }

    // Warm `sushi_m5_fast8_rerank_batch` (n=2) for FAST8 heads.
    if (mode == .fast8) {
        const groups: c_int = 4;
        const x = try api.zeros(&.{ 2, 128 }, .bfloat16);
        defer api.free(x);
        const w = try api.zeros(&.{ 4, 128 }, .int8);
        defer api.free(w);
        const sc = try api.zeros(&.{ 1, 4 }, .float16);
        defer api.free(sc);
        const ids = try api.zeros(&.{ 2, groups }, .uint32);
        defer api.free(ids);
        var cfg: api.KernelConfig = .{ .grid = .{ 32 * groups, 2, 1 }, .group = .{ 128, 1, 1 } };
        try cfg.addOutput(&.{ 2, groups }, .float32);
        const scores = try api.launch1(try mlp.kernel(specs[5]), &.{ x, w, sc, ids }, &cfg);
        defer api.free(scores);
        try api.evalAll(&.{scores});
    }
}

/// Device-only batched draft pick returning `[n] uint32` token ids and `[n] float32` confidences
/// (`1 <= n <= max_slots`) without calling `evalAll`, allowing multi-step single-CB execution.
pub fn pickDraftBatchDevice(m: *Model, h: A) !DevicePick {
    const o = m.weights.output;
    const v: c_int = @intCast(m.config.vocab_size);
    const d: c_int = @intCast(m.config.dim);
    const n = try mlp.rows(h, d);
    if (n <= 0 or n > max_slots) return error.TensorShape;
    if (n == 1) return pickDraftDevice(m, h);
    if (!o.hasLora() and supportsCoarse(o.mode, v, d) and !@import("../io_util.zig").diagEnvOnCached(&full, "SUSHI_LMHEAD_FULL")) {
        if (try coarse(m, d, v)) |pair| {
            // Share one rotation. FAST6-G1 retains F32 for exact reranking; BF16 reranks the plain rows.
            const g1 = o.mode == .fast6_g1;
            const promoted = if (g1) try api.astype(h, .float32) else api.none;
            defer api.free(promoted);
            const x = try fast8.rotateA16Rows(m.s, if (g1) promoted else h, .zero);
            defer api.free(x);
            const rounded = if (g1) try api.astype(x, .bfloat16) else api.none;
            defer api.free(rounded);
            const query = if (g1) rounded else x;
            const groups = candidateCount(v);
            const ids = try coarseBatch(query, pair, groups, n);
            defer api.free(ids);
            const scores = try rerankDraft(m, if (o.mode == .bf16) h else x, ids, groups, n);
            defer api.free(scores);
            return pickRowsLaunch(scores, ids, n);
        }
    }
    const logits = try m.lmHead(h);
    defer api.free(logits);
    return pickRowsLaunch(logits, null, n);
}

pub fn pickDraftBatch(m: *Model, h: A, out: []Pick) !void {
    const d: c_int = @intCast(m.config.dim);
    const n = try mlp.rows(h, d);
    if (n != out.len or n > max_slots) return error.TensorShape;
    return readPicks(try pickDraftBatchDevice(m, h), m.config.vocab_size, out);
}

fn pack(row: [32]f32) u32 {
    var bits: u32 = 0;
    for (row, 0..) |v, i| bits |= @as(u32, @intFromBool(v >= 0)) << @intCast(i);
    return bits;
}

fn referencePick(scores: []const f32, ids: []const u32) Pick {
    var best: usize = 0;
    for (scores, 0..) |v, i| if (v > scores[best] or (v == scores[best] and ids[i] < ids[best])) {
        best = i;
    };
    var sum: f32 = 0;
    for (scores) |v| sum += @exp(v - scores[best]);
    return .{ .id = ids[best], .conf = std.math.clamp(-@log(@max(sum - 1, 1e-6)), -12, 12) };
}

pub fn checkPacking() !void {
    var row: [32]f32 = undefined;
    for (&row, 0..) |*v, i| v.* = @as(f32, @floatFromInt(i % 4)) - 2;
    try std.testing.expectEqual(@as(u32, 0xcccccccc), pack(row));
}

pub fn checkConfidence() !void {
    try std.testing.expectEqual(@as(c_int, 0), candidateCount(-16));
    try std.testing.expectEqual(@as(c_int, 0), candidateCount(0));
    try std.testing.expectEqual(@as(c_int, 1024), candidateCount(1024));
    try std.testing.expectEqual(@as(c_int, 1024), candidateCount(2048));
    try std.testing.expectEqual(@as(c_int, 2048), candidateCount(4096));
    try std.testing.expectEqual(@as(c_int, 1024), candidateCount(4097));
    try std.testing.expectEqual(@as(c_int, 1024), candidateCount(32768));
    var prev = candidateCount(1);
    for (2..4 * buckets + 1) |vi| {
        const cur = candidateCount(@intCast(vi));
        try std.testing.expect(cur >= prev and cur <= 2 * buckets);
        prev = cur;
    }
    const p = referencePick(&.{ 1000, 999, 1000 }, &.{ 17, 2, 5 });
    try std.testing.expectEqual(5, p.id);
    try std.testing.expectApproxEqAbs(@as(f32, -@log(1 + @exp(-1.0))), p.conf, 1e-6);
    try std.testing.expectEqual(0, referencePick(&.{ 0, 0 }, &.{ 1, 2 }).conf);
    try std.testing.expectApproxEqAbs(@as(f32, 2.944439), referencePick(&.{ @log(19.0), 0 }, &.{ 1, 2 }).conf, 1e-5);
    try std.testing.expectEqual(12, referencePick(&.{-999}, &.{7}).conf);
}

pub fn checkRecall() !void {
    const Batch = @Vector(128, f32);
    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();
    const x = try std.testing.allocator.alloc(Batch, 3072);
    defer std.testing.allocator.free(x);
    for (x) |*vec| {
        var a: [128]f32 = undefined;
        for (&a) |*f| f.* = rng.floatNorm(f32);
        vec.* = a;
    }
    const quant = try std.testing.allocator.alloc(Batch, x.len);
    defer std.testing.allocator.free(quant);
    const zero: Batch = @splat(0);
    const one: Batch = @splat(1);
    var mean = zero;
    for (x) |vec| mean += @abs(vec);
    const threshold = mean * @as(Batch, @splat(0.7979 / 3072.0));
    for (x, quant) |vec, *q| {
        const mag = one + @select(f32, @abs(vec) >= threshold, one, zero);
        q.* = @select(f32, vec >= zero, mag, -mag);
    }
    const neg: Batch = @splat(-std.math.inf(f32));
    var peak = neg;
    var retained = neg;
    const groups: usize = comptime candidateCount(4096);
    for (0..groups) |_| {
        var best = neg;
        var exact = neg;
        for (0..4096 / groups) |_| {
            var w: [3072]f32 = undefined;
            var sum: f32 = 0;
            for (&w) |*f| {
                f.* = rng.floatNorm(f32);
                sum += @abs(f.*);
            }
            const scale = sum / 3072.0;
            var a: Batch = @splat(0);
            var b: Batch = @splat(0);
            for (w, 0..) |weight, k| {
                a = @mulAdd(Batch, x[k], @splat(weight), a);
                b += if (weight >= 0) quant[k] else -quant[k];
            }
            b *= @as(Batch, @splat(scale));
            peak = @max(peak, a);
            exact = @select(f32, b > best, a, exact);
            best = @max(best, b);
        }
        retained = @max(retained, exact);
    }
    var hits: usize = 0;
    inline for (0..128) |i| hits += @intFromBool(peak[i] == retained[i]);
    try std.testing.expect(hits * 100 > 99 * 128);
}

pub fn checkGpu() !void {
    try checkSpikedRecall();
    try checkBf16Head();
    try checkBucketTail();
    for ([_]f32{ 0, @log(19.0), 100 }, [_]f32{ 0, 2.944439, 12 }) |gap, expected| {
        const scores = try api.newData(&[2]f32{ gap, 0 }, &.{2}, .float32);
        defer api.free(scores);
        try std.testing.expectApproxEqAbs(expected, (try pick(scores, null, 2)).conf, 1e-5);
    }
    const previous = full;
    defer full = previous;
    full = false;
    var m: Model = undefined;
    m.s = api.stream();
    m.storage = @import("../trunk.zig").Weights.init(std.testing.allocator);
    defer m.storage.deinit();
    var cfg: @import("mistral5_config.zig").Config = undefined;
    cfg.dim = 128;
    cfg.vocab_size = 2048;
    m.config = cfg;
    var h: [128]u16 = @splat(0);
    h[0] = 0x3f80;
    const x = try api.newData(&h, &.{ 1, 128 }, .bfloat16);
    defer api.free(x);
    const rotated = try @import("../fast8_dense.zig").rotateA16Rows(m.s, x, .zero);
    defer api.free(rotated);
    const data = try api.data(u16, rotated);
    const w = try std.testing.allocator.alloc(i8, 2048 * 128);
    defer std.testing.allocator.free(w);
    @memset(w, 0);
    for (data, 0..) |bits, i| w[1573 * 128 + i] = if (bits & 0x8000 == 0) 1 else -1;
    const scales: [2048]f16 = @splat(1);
    var weights: @import("mistral5_weights.zig").ModelWeights = undefined;
    weights.output = .{ .mode = .fast8, .weight = try api.newData(w.ptr, &.{ 2048, 128 }, .int8) };
    m.weights = weights;
    defer api.free(m.weights.output.weight);
    m.weights.output.scales = try api.newData(&scales, &.{ 1, 2048 }, .float16);
    defer api.free(m.weights.output.scales);
    const first = try pickDraft(&m, x);
    try std.testing.expectEqual(1573, first.id);
    const value: f32 = @bitCast(@as(u32, data[0] & 0x7fff) << 16);
    const tail = @exp(-128 * value);
    try std.testing.expectApproxEqAbs(@min(12, -@log((buckets - 1) * tail)), first.conf, 1e-4);
    try std.testing.expectEqual(first, try pickDraft(&m, x));
    try std.testing.expectEqual(2, m.storage.map.count());
    // Vary the logit gap below saturation across both halves of the largest tile.
    var batch_h: [8][128]u16 = @splat(@splat(0));
    for (&batch_h, 0..) |*row, i| row[0] = @as(u16, 0x3e00) + @as(u16, @intCast(i)) * 32;
    const many = try api.newData(&batch_h, &.{ 8, 128 }, .bfloat16);
    defer api.free(many);
    var picks: [8]Pick = undefined;
    try pickDraftBatch(&m, many, &picks);
    {
        var dev_picks: [8]Pick = undefined;
        try readPicks(try pickDraftBatchDevice(&m, many), m.config.vocab_size, &dev_picks);
        for (picks, dev_picks) |sync_p, dev_p| {
            try std.testing.expectEqual(sync_p.id, dev_p.id);
            try std.testing.expectEqual(sync_p.conf, dev_p.conf);
        }
    }
    for (picks, 0..) |p, i| {
        const row = try @import("mistral5_model.zig").rows(many, i, i + 1);
        defer api.free(row);
        const solo = try pickDraft(&m, row);
        try std.testing.expectEqual(solo.id, p.id);
        try std.testing.expect(@abs(solo.conf - p.conf) < 1e-4);
    }
    const packed_rows = (try coarse(&m, 128, 2048)).?;
    try std.testing.expectEqual(2048 * 4, api.size(packed_rows[0]));
    const codes = try api.data(u32, packed_rows[0]);
    const means = try api.data(f16, packed_rows[1]);
    try std.testing.expectEqual(0, means[0]);
    try std.testing.expectEqual(1, means[1573]);
    try std.testing.expectEqual(std.math.maxInt(u32), codes[0]);
    for (0..4) |j| {
        var row: [32]f32 = undefined;
        for (&row, 0..) |*a, i| a.* = @floatFromInt(w[1573 * 128 + 32 * j + i]);
        try std.testing.expectEqual(pack(row), codes[1573 * 4 + j]);
    }

    full = true;
    const all = try pickDraft(&m, x);
    try std.testing.expectEqual(first.id, all.id);
    try std.testing.expectApproxEqAbs(@min(12, -@log(2047 * tail)), all.conf, 1e-4);

    full = false;
    const table = try api.zeros(&.{ 2048, 128 }, .bfloat16);
    defer api.free(table);
    const saved = m.weights.output;
    defer m.weights.output = saved;
    m.weights.output = .{ .weight = table };
    const tied = try pickDraft(&m, x);
    try std.testing.expectEqual(0, tied.id);
    // A shortlisted BF16 head normalizes over its candidates, the full head over every row.
    const rivals: f32 = if (bf16Coarse()) buckets - 1 else 2047;
    try std.testing.expectApproxEqAbs(-@log(rivals), tied.conf, 1e-6);

    // Opposite queries must select different rows from the same bucket.
    const words = comptime @import("../fast6_g1_tables.zig").wordsForK(128);
    const packed_rows_g1 = try std.testing.allocator.alloc([words]u32, 2048);
    defer std.testing.allocator.free(packed_rows_g1);
    @memset(packed_rows_g1, @splat(0));
    var sc: [2048]f32 = @splat(0);
    for ([_]usize{ 549, 1573 }, 0..) |id, side| {
        sc[id] = 0.5;
        for (data, 0..) |bits, i| {
            if ((bits >> 15) != side) packed_rows_g1[id][16 + i / 16] |= @as(u32, 2) << @intCast(2 * (i % 16));
        }
    }
    const g1_w = try api.newData(packed_rows_g1.ptr, &.{ 2048, words }, .int32);
    defer api.free(g1_w);
    const g1_sc = try api.newData(&sc, &.{ 1, 2048 }, .float32);
    defer api.free(g1_sc);
    m.weights.output = .{ .mode = .fast6_g1, .weight = g1_w, .scales = g1_sc };
    var opposite = [2][128]u16{ h, h };
    opposite[1][0] ^= 0x8000;
    const queries = try api.newData(&opposite, &.{ 2, 128 }, .bfloat16);
    defer api.free(queries);
    try pickDraftBatch(&m, queries, picks[0..2]);
    {
        var dev_g1: [2]Pick = undefined;
        try readPicks(try pickDraftBatchDevice(&m, queries), m.config.vocab_size, &dev_g1);
        for (picks[0..2], dev_g1) |sync_p, dev_p| {
            try std.testing.expectEqual(sync_p.id, dev_p.id);
            try std.testing.expectEqual(sync_p.conf, dev_p.conf);
        }
    }
    try std.testing.expectEqual(549, picks[0].id);
    try std.testing.expectEqual(1573, picks[1].id);
    const solo = try pickDraft(&m, x);
    try std.testing.expectEqual(picks[0].id, solo.id);
    try std.testing.expectApproxEqAbs(picks[0].conf, solo.conf, 1e-4);
    try std.testing.expectEqual(@as(usize, if (bf16Coarse()) 6 else 4), m.storage.map.count());
}

/// GPUs without NAX shortlist a BF16 head: each query's planted row must survive the sign
/// buckets, and a joined batch must pick what each row picks alone.
fn checkBf16Head() !void {
    if (!bf16Coarse()) return;
    const d = 1024;
    const v = 8192;
    const trials = 12;
    const alloc = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(7);
    const rng = prng.random();
    const bf = struct {
        fn of(x: f32) u16 {
            return @intCast(@as(u32, @bitCast(mlp.bf(x))) >> 16);
        }
    }.of;
    const h = try alloc.alloc(u16, trials * d);
    defer alloc.free(h);
    for (h) |*a| a.* = bf(rng.floatNorm(f32));
    const w = try alloc.alloc(u16, v * d);
    defer alloc.free(w);
    for (w) |*a| a.* = bf(rng.floatNorm(f32) * 0.02);
    for (0..trials) |i| {
        const id = (i * 7919 + 1573) % v;
        for (w[id * d ..][0..d], h[i * d ..][0..d]) |*a, bits| {
            const z: f32 = @bitCast(@as(u32, bits) << 16);
            a.* = bf(@as(f32, @bitCast(@as(u32, a.*) << 16)) + 0.05 * z);
        }
    }
    const inputs = try api.newData(h.ptr, &.{ trials, d }, .bfloat16);
    defer api.free(inputs);
    var m: Model = undefined;
    m.s = api.stream();
    m.storage = @import("../trunk.zig").Weights.init(alloc);
    defer m.storage.deinit();
    m.config.dim = d;
    m.config.vocab_size = v;
    m.weights.output = .{ .weight = try api.newData(w.ptr, &.{ v, d }, .bfloat16) };
    defer api.free(m.weights.output.weight);
    const previous = full;
    defer full = previous;
    full = false;
    var batch: [4]Pick = undefined;
    const first_four = try @import("mistral5_model.zig").rows(inputs, 0, batch.len);
    defer api.free(first_four);
    try pickDraftBatch(&m, first_four, &batch);
    for (0..trials) |i| {
        const row = try @import("mistral5_model.zig").rows(inputs, i, i + 1);
        defer api.free(row);
        full = true;
        const exact = try pickDraft(&m, row);
        try std.testing.expectEqual((i * 7919 + 1573) % v, exact.id);
        full = false;
        const solo = try pickDraft(&m, row);
        try std.testing.expectEqual(exact.id, solo.id);
        if (i < batch.len) {
            try std.testing.expectEqual(solo.id, batch[i].id);
            try std.testing.expect(@abs(solo.conf - batch[i].conf) < 1e-4);
        }
    }
    try std.testing.expectEqual(2, m.storage.map.count());
}

fn checkSpikedRecall() !void {
    const d = 5632;
    const v = 32768;
    const trials = 100;
    try std.testing.expectEqual(1024, candidateCount(v));
    const alloc = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(42);
    const rng = prng.random();
    const h = try alloc.alloc(u16, trials * d);
    defer alloc.free(h);
    for (h) |*a| a.* = @intCast(@as(u32, @bitCast(rng.floatNorm(f32))) >> 16);
    const inputs = try api.newData(h.ptr, &.{ trials, d }, .bfloat16);
    defer api.free(inputs);
    var m: Model = undefined;
    m.s = api.stream();
    m.storage = @import("../trunk.zig").Weights.init(alloc);
    defer m.storage.deinit();
    m.config.dim = d;
    m.config.vocab_size = v;
    const rotated = try fast8.rotateA16Rows(m.s, inputs, .zero);
    defer api.free(rotated);
    const x = try api.data(u16, rotated);
    const w = try alloc.alloc(i8, v * d);
    defer alloc.free(w);
    for (w) |*a| a.* = @intFromFloat(@round(std.math.clamp(rng.floatNorm(f32) * 24, -127, 127)));
    // Add a correlated component to a different row for each query.
    for (0..trials) |i| {
        const id = (i * 7919 + 1573) % v;
        for (w[id * d ..][0..d], x[i * d ..][0..d]) |*a, bits| {
            const z: f32 = @bitCast(@as(u32, bits) << 16);
            a.* +|= @intFromFloat(@round(6 * z));
        }
    }
    const sc = try alloc.alloc(f16, v * (d / 128));
    defer alloc.free(sc);
    @memset(sc, 1.0 / 24.0);
    m.weights.output = .{ .mode = .fast8, .weight = try api.newData(w.ptr, &.{ v, d }, .int8) };
    defer api.free(m.weights.output.weight);
    m.weights.output.scales = try api.newData(sc.ptr, &.{ d / 128, v }, .float16);
    defer api.free(m.weights.output.scales);
    const previous = full;
    defer full = previous;
    full = false;
    var batch: [4]Pick = undefined;
    const first_four = try @import("mistral5_model.zig").rows(inputs, 0, 4);
    defer api.free(first_four);
    try pickDraftBatch(&m, first_four, &batch);
    for (0..trials) |i| {
        const row: c_int = @intCast(i);
        const input_row = try api.slice(inputs, &.{ row, 0 }, &.{ row + 1, d }, &.{ 1, 1 });
        defer api.free(input_row);
        full = true;
        const exact = try pickDraft(&m, input_row);
        try std.testing.expectEqual((i * 7919 + 1573) % v, exact.id);
        full = false;
        const solo = try pickDraft(&m, input_row);
        try std.testing.expectEqual(exact.id, solo.id);
        if (i < batch.len) {
            try std.testing.expectEqual(solo.id, batch[i].id);
            try std.testing.expect(@abs(solo.conf - batch[i].conf) < 1e-4);
        }
    }
    try std.testing.expectEqual(2, m.storage.map.count());
}

fn checkBucketTail() !void {
    const v = 5 * buckets + 3;
    const d = 3072;
    const x = try api.zeros(&.{ 1, d }, .bfloat16);
    defer api.free(x);
    const codes = try api.zeros(&.{ v, d / 32 }, .uint32);
    defer api.free(codes);
    // All rows disagree. The smallest scale wins, with a tie across SIMD groups.
    var scales: [v]f16 = @splat(2);
    scales[v - 1] = 0;
    scales[4 * buckets + 1] = 1;
    scales[buckets + 1] = 1;
    const sc = try api.newData(&scales, &.{v}, .float16);
    defer api.free(sc);
    var cfg: api.KernelConfig = .{ .grid = .{ 128 * buckets, 1, 1 }, .group = .{ 128, 1, 1 } };
    try cfg.addOutput(&.{buckets}, .uint32);
    const ids = try api.launch1(try mlp.kernel(specs[1]), &.{ x, codes, sc }, &cfg);
    defer api.free(ids);
    const winners = try api.data(u32, ids);
    for (winners, 0..) |id, b| try std.testing.expectEqual(@as(u32, @intCast(switch (b) {
        1 => buckets + 1,
        2 => v - 1,
        else => b,
    })), id);
}
