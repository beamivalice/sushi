//! The compressed indexer's decode launches. `scores`: the query's and every pooled key's tail rotated as they are
//! staged (`hy4_rope.tail`'s arithmetic, keys at their groups' first slots), then `sparse.indexScores`' relu-weighted
//! sum, one key a group of `IH` lanes (a head each, its dot over the channels in order) and the heads summed in order
//! by the key's first lane: the bytes of the two rope launches and the score launch, with no rotated copy of the keys.
const std = @import("std");
const log = @import("../log.zig");
const api = @import("../tensor/api.zig");
const nax_gate = @import("../nax_gate.zig");
const Arr = api.Arr;
const Rotary = @import("hy4_forward_types.zig").Rotary;
const Ops = @import("../tensor_ops.zig").Ops;
const kcfg = @import("hy4_row.zig");
const sparse = @import("../sparse_select.zig");

/// Threads a score threadgroup runs: `TG / IH` keys.
const score_tg = 256;

// No contract pragma: the rope and the dots are written as `hy4_rope.tail` and `sparse.indexScores` write them, under
// the same default.
const msl = @import("msl.zig").index;
pub const score_source = msl.score_source;
pub const pick_source = msl.pick_source;
pub const wide_score_source = msl.wide_score_source;
pub const wide_score_sg_source = msl.wide_score_sg_source;
pub const wide_nax_header = msl.wide_nax_header;
pub const wide_score_nax_source = msl.wide_score_nax_source;

var score_kernel: ?api.Kernel = null;

fn scoreKernel() !api.Kernel {
    if (score_kernel) |k| return k;
    const k = try api.createKernel("sushi_hy4_index_scores", &.{ "q", "keys", "w", "meta", "wsc", "thw" }, &.{"scores"}, score_source, "", true, false);
    score_kernel = k;
    return k;
}

/// The most rows a score launch takes: a decode or copy-draft block. Each row's threadgroups rotate their keys again,
/// which a prefill span's rows would repeat where the chain rotates once a span.
pub const rows_max = 16;

/// Whether `scores` takes the query rows `q` [T, IH·IHD] f32 (unrotated) against the pooled keys `keys` [G, IHD] f32
/// (unrotated: the pool's; BF16 keys rotate through MLX's rope, which rounds them), `heads` lanes a key and the rotated
/// tail within a head.
pub fn scoresApply(s: api.Stream, q: Arr, keys: Arr, heads: c_int, rope_dims: c_int) bool {
    const qs = api.getShape(q);
    const ks = api.getShape(keys);
    if (qs.len != 2 or ks.len != 2 or qs[0] < 1 or qs[0] > rows_max or heads <= 0 or heads > 32 or @rem(32, heads) != 0) return false;
    const d = ks[1];
    const sm_need: i64 = @as(i64, heads + @divExact(score_tg, heads)) * (@as(i64, d) + 1);
    return api.streamIsGpu(s) and qs[1] == heads * d and ks[0] > 0 and @rem(rope_dims, 2) == 0 and rope_dims > 0 and
        rope_dims <= d and sm_need <= 5160 and api.dtype(q) == .float32 and api.dtype(keys) == .float32;
}

const Key = struct { t: c_int, nb: c_int, ih: c_int, ihd: c_int, nope: c_int, half: c_int, theta_bits: c_int, kscale: c_int };
var cfgs: kcfg.Cache(Key) = .{};

fn build(k: Key) !kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    const kpt = @divExact(score_tg, k.ih);
    try cfg.addOutput(&.{ k.t, k.nb }, .float32);
    cfg.grid = .{ @divTrunc(k.nb + kpt - 1, kpt) * score_tg, 1, 1 };
    cfg.group = .{ score_tg, 1, 1 };
    const theta: f32 = @bitCast(k.theta_bits);
    inline for (.{ "TG", "IH", "IHD", "NOPE", "HALF", "BASE", "QSCALE", "KSCALE" }, .{ score_tg, k.ih, k.ihd, k.nope, k.half, kcfg.bits(std.math.log2(theta)), kcfg.bits(1.0), k.kscale }) |n, v|
        try cfg.addTemplate(n, .{ .int = v });
    return cfg;
}

/// The indexer's scores [T, G] f32 of the query rows `q` [T, heads·d] at positions `p0..` against the pooled keys
/// `keys` [G, d], group g's key at position `g · ratio` (`scoresApply`): head h's query and each key with their
/// trailing `rope_dims` rotated (θ `theta`), then `Σ_h w_h · wscale · relu(q_h · k_g)` with `w` [T, heads] f32, -inf at
/// and past each row's own group (`(p0 + t) / ratio`). The bytes of `fwd.recallAt`'s rope, key rotation and
/// `sparse.indexScores`. The caller frees the result.
pub fn scores(_: api.Stream, q: Arr, keys: Arr, w: Arr, heads: c_int, rope_dims: c_int, theta: f32, wscale: f32, p0: c_int, ratio: c_int, rotary: Rotary) !Arr {
    const ks = api.getShape(keys);
    const d = ks[1];
    if (heads <= 0 or heads > 32 or @rem(32, heads) != 0) return error.Hy4IndexScratch;
    const sm_need: i64 = @as(i64, heads + @divExact(score_tg, heads)) * (@as(i64, d) + 1);
    if (sm_need > 5160) return error.Hy4IndexScratch;
    const half = @divExact(rope_dims, 2);
    const cfg = try cfgs.get(.{ .t = api.getShape(q)[0], .nb = ks[0], .ih = heads, .ihd = d, .nope = d - rope_dims, .half = half, .theta_bits = kcfg.bits(theta), .kscale = kcfg.bits(@floatFromInt(ratio)) }, build);
    const mv = [_]i32{ p0, ratio, rotary.total(), rotary.delta };
    const meta = try api.newData(&mv, &.{mv.len}, .int32);
    defer api.free(meta);
    const sv = [_]f32{wscale};
    const wsc = try api.newData(&sv, &.{1}, .float32);
    defer api.free(wsc);
    return api.launch1(try scoreKernel(), &.{ q, keys, w, meta, wsc, rotary.table orelse meta }, cfg);
}

/// `pick`: the top-k of each row's scores (`sparse.TOPK_BODY`, one threadgroup a row: the picks in ascending order,
/// ties to the lower index), each pick written where `hy4_chain.recallGroups` and `recalledRows` write it (its group,
/// its key rows and keep flags, in their f32 order), and the row's own group last.
var pick_kernel: ?api.Kernel = null;

fn pickKernel() !api.Kernel {
    if (pick_kernel) |k| return k;
    const k = try api.createKernel("sushi_hy4_index_pick", &.{ "x", "kk", "meta" }, &.{ "groups", "rows", "keep" }, pick_source, sparse.TOPK_HEADER, true, false);
    pick_kernel = k;
    return k;
}

/// Threads a pick threadgroup runs (the picks do not depend on it); null takes `sparse.shared().topk_tg`. A test seam.
pub var pick_tg: ?usize = null;

/// Whether `pick` takes `k` picks of each row of `scores` [T, G]: the rows `sparse.topkIndices` leaves in one
/// threadgroup a row.
pub fn pickApplies(s: api.Stream, scores_: Arr, k: c_int) bool {
    const sh = api.getShape(scores_);
    return api.streamIsGpu(s) and sh.len == 2 and k >= 1 and k <= sh[1] and api.dtype(scores_) == .float32 and
        sparse.topkSplits(@intCast(sh[0]), @intCast(sh[1]), @intCast(k)) == 1;
}

const PickKey = struct { t: c_int, k: c_int, ratio: c_int, tg: c_int };
var pick_cfgs: kcfg.Cache(PickKey) = .{};

fn buildPick(k: PickKey) !kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    const width = (k.k + 1) * k.ratio;
    try cfg.addOutput(&.{ k.t, k.k + 1 }, .float32);
    try cfg.addOutput(&.{ k.t, width }, .uint32);
    try cfg.addOutput(&.{ k.t, width }, .bool_);
    cfg.grid = .{ k.tg, k.t, 1 };
    cfg.group = .{ k.tg, 1, 1 };
    try cfg.addTemplate("TG", .{ .int = k.tg });
    return cfg;
}

pub const Picked = struct { groups: Arr, rows: Arr, keep: Arr };

/// The `k` best groups of each row of `scores` [T, G] and its own group, for rows at positions `p0..` over `n` keys
/// (`pickApplies`): `groups` [T, k + 1] f32 (`fwd.recallAt`'s), and the key rows [T, (k + 1)·ratio] uint32 and their
/// keep mask (`fwd.recalledRows`'). The bytes of `sparse.topkIndices`, `hy4_chain.recallGroups` and
/// `hy4_chain.recalledRows`. The caller frees all three.
pub fn pick(_: api.Stream, scores_: Arr, k: c_int, p0: c_int, n: c_int, ratio: c_int) !Picked {
    const tg: c_int = @intCast(pick_tg orelse sparse.shared().topk_tg);
    const cfg = try pick_cfgs.get(.{ .t = api.getShape(scores_)[0], .k = k, .ratio = ratio, .tg = tg }, buildPick);
    // k rides in a buffer, as `sparse.topkIndices` takes it.
    const kv = [_]i32{k};
    const kk = try api.newData(&kv, &.{1}, .int32);
    defer api.free(kk);
    const mv = [_]i32{ p0, ratio, n };
    const meta = try api.newData(&mv, &.{3}, .int32);
    defer api.free(meta);
    const out = try api.launch3(try pickKernel(), &.{ scores_, kk, meta }, cfg);
    return .{ .groups = out[0], .rows = out[1], .keep = out[2] };
}

// 8 rows by 32 keys a threadgroup (a simdgroup a row, a lane a key), the queries and keys staged 16 channels at a
// time: each head's dot sums its channels in order, as `sparse.indexScores` does, so the bytes are its. A tile past
// every row's seen groups writes -inf and reads nothing.

var wide_score_kernel: ?api.Kernel = null;

fn wideScoreKernel() !api.Kernel {
    if (wide_score_kernel) |k| return k;
    const k = try api.createKernel("sushi_hy4_index_wide", &.{ "q", "keys", "w", "meta", "wsc" }, &.{"scores"}, wide_score_source, "", true, false);
    wide_score_kernel = k;
    return k;
}

const WideKey = struct { l: c_int, nb: c_int, ih: c_int, ihd: c_int };
var wide_cfgs: kcfg.Cache(WideKey) = .{};

fn buildWide(k: WideKey) !kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ k.l, k.nb }, .float32);
    cfg.grid = .{ @divTrunc(k.nb + 31, 32) * 256, @divTrunc(k.l + 7, 8), 1 };
    cfg.group = .{ 256, 1, 1 };
    try cfg.addTemplate("IH", .{ .int = k.ih });
    try cfg.addTemplate("IHD", .{ .int = k.ihd });
    return cfg;
}

/// Whether `wideScores` serves `q` [T, heads, dim] against `keys` [groups, dim] with head weights `w` [T, heads]:
/// f32, a GPU stream, heads in fours up to 32, dim in sixteens.
pub fn wideScoresApply(s: api.Stream, q: Arr, keys: Arr, w: Arr) bool {
    if (!api.streamIsGpu(s)) return false;
    const qs = api.getShape(q);
    const ks = api.getShape(keys);
    const ws = api.getShape(w);
    if (qs.len != 3 or ks.len != 2 or ws.len != 2) return false;
    if (qs[0] <= 0 or ks[0] <= 0 or qs[1] <= 0 or qs[1] > 32 or @rem(qs[1], 4) != 0 or qs[2] <= 0 or @rem(qs[2], 16) != 0) return false;
    if (ks[1] != qs[2] or ws[0] != qs[0] or ws[1] != qs[1]) return false;
    return api.dtype(q) == .float32 and api.dtype(keys) == .float32 and api.dtype(w) == .float32;
}

/// `sparse.indexScores` of a prefill span, its bytes, as one tiled launch: each row's score of every group it sees
/// (from `p0`, `ratio` tokens a group), -inf past them.
pub fn wideScores(_: api.Stream, q: Arr, keys: Arr, w: Arr, wscale: f32, p0: i32, ratio: usize) !Arr {
    const qs = api.getShape(q);
    const ks = api.getShape(keys);
    if (qs.len != 3 or ks.len != 2 or qs[1] <= 0 or qs[1] > 32 or @rem(qs[1], 4) != 0 or qs[2] <= 0 or @rem(qs[2], 16) != 0) return error.Hy4IndexScratch;
    const cfg = try wide_cfgs.get(.{ .l = qs[0], .nb = ks[0], .ih = qs[1], .ihd = qs[2] }, buildWide);
    const mv = [_]i32{ p0, @intCast(ratio) };
    const meta = try api.newData(&mv, &.{2}, .int32);
    defer api.free(meta);
    const sv = [_]f32{wscale};
    const wsc = try api.newData(&sv, &.{1}, .float32);
    defer api.free(wsc);
    return api.launch1(try wideScoreKernel(), &.{ q, keys, w, meta, wsc }, cfg);
}

/// Strict f32 `simdgroup_float8x8` prefill indexer scores: 8 query rows × 32 keys per threadgroup (1 simdgroup/row),
/// keeping every dot product and head sum in f32 while accelerating `Q @ K^T` on the FP32 matrix unit.
var wide_score_sg_kernel: ?api.Kernel = null;

fn wideScoreSgKernel() !api.Kernel {
    if (wide_score_sg_kernel) |k| return k;
    const k = try api.createKernel("sushi_hy4_index_wide_sg", &.{ "q", "keys", "w", "meta", "wsc" }, &.{"scores"}, wide_score_sg_source, "", true, false);
    wide_score_sg_kernel = k;
    return k;
}

pub fn wideScoresSgApply(s: api.Stream, q: Arr, keys: Arr, w: Arr) bool {
    if (!wideScoresApply(s, q, keys, w)) return false;
    const qs = api.getShape(q);
    return (qs[1] == 8 or qs[1] == 16) and @rem(qs[2], 32) == 0;
}

pub fn wideScoresSg(_: api.Stream, q: Arr, keys: Arr, w: Arr, wscale: f32, p0: i32, ratio: usize) !Arr {
    const qs = api.getShape(q);
    const ks = api.getShape(keys);
    if (qs.len != 3 or ks.len != 2 or (qs[1] != 8 and qs[1] != 16) or qs[2] <= 0 or @rem(qs[2], 32) != 0) return error.Hy4IndexScratch;
    const cfg = try wide_cfgs.get(.{ .l = qs[0], .nb = ks[0], .ih = qs[1], .ihd = qs[2] }, buildWide);
    const mv = [_]i32{ p0, @intCast(ratio) };
    const meta = try api.newData(&mv, &.{2}, .int32);
    defer api.free(meta);
    const sv = [_]f32{wscale};
    const wsc = try api.newData(&sv, &.{1}, .float32);
    defer api.free(wsc);
    return api.launch1(try wideScoreSgKernel(), &.{ q, keys, w, meta, wsc }, cfg);
}

var wide_score_nax_kernel: ?api.Kernel = null;

fn wideScoreNaxKernel() !api.Kernel {
    if (wide_score_nax_kernel) |k| return k;
    const k = try api.createKernel("sushi_hy4_index_wide_nax", &.{ "q", "keys", "w", "meta", "wsc" }, &.{"scores"}, wide_score_nax_source, wide_nax_header, true, false);
    wide_score_nax_kernel = k;
    return k;
}

const WideNaxKey = struct { l: c_int, nb: c_int, ihd: c_int };
var wide_nax_cfgs: kcfg.Cache(WideNaxKey) = .{};

fn buildWideNax(k: WideNaxKey) !kcfg.Config {
    const cfg = try api.newKernelConfig();
    errdefer api.freeKernelConfig(cfg);
    try cfg.addOutput(&.{ k.l, k.nb }, .float32);
    cfg.grid = .{ @divTrunc(k.nb + 63, 64) * 256, @divTrunc(k.l + 7, 8), 1 };
    cfg.group = .{ 256, 1, 1 };
    try cfg.addTemplate("IHD", .{ .int = k.ihd });
    return cfg;
}

pub fn wideScoresNaxApply(s: api.Stream, q: Arr, keys: Arr, w: Arr) bool {
    if (!nax_gate.verifyQmmNaxAvailable() or !wideScoresApply(s, q, keys, w)) return false;
    const qs = api.getShape(q);
    return qs[1] == 16 and @rem(qs[2], 16) == 0;
}

pub fn wideScoresNax(_: api.Stream, q: Arr, keys: Arr, w: Arr, wscale: f32, p0: i32, ratio: usize) !Arr {
    const qs = api.getShape(q);
    const ks = api.getShape(keys);
    const cfg = try wide_nax_cfgs.get(.{ .l = qs[0], .nb = ks[0], .ihd = qs[2] }, buildWideNax);
    const mv = [_]i32{ p0, @intCast(ratio) };
    const meta = try api.newData(&mv, &.{2}, .int32);
    defer api.free(meta);
    const sv = [_]f32{wscale};
    const wsc = try api.newData(&sv, &.{1}, .float32);
    defer api.free(wsc);
    return api.launch1(try wideScoreNaxKernel(), &.{ q, keys, w, meta, wsc }, cfg);
}

/// Probes `sparse.shared().topk_tg` (`sparse.probeTopk`, the shared kernels') and `pick_tg` (`sushi_hy4_index_pick`), halving
/// each while Metal rejects the launch's threadgroup size on constrained GPUs (e.g. 576 cap on M1/M2).
pub fn probeTopk(s: api.Stream) !void {
    const scope = api.enter(s);
    defer scope.end();
    const widest = sparse.shared().topk_tg;
    const saved_pick_tg = pick_tg;
    errdefer {
        sparse.shared().topk_tg = widest;
        pick_tg = saved_pick_tg;
    }
    try sparse.probeTopk(s);
    var cur_pick = saved_pick_tg orelse sparse.shared().topk_tg;
    const pick_widest = cur_pick;
    while (true) {
        pick_tg = cur_pick;
        probePickOnce(s) catch |e| switch (e) {
            error.ThreadGroupTooLarge => {
                if (cur_pick <= 32) return e;
                cur_pick /= 2;
                continue;
            },
            else => return e,
        };
        if (cur_pick < pick_widest) log.info("[hy4] index pick runs {d} threads a group on this GPU (widest {d})\n", .{ cur_pick, pick_widest });
        if (cur_pick == sparse.shared().topk_tg) pick_tg = null;
        return;
    }
}

fn probePickOnce(s: api.Stream) !void {
    var o: Ops = .{ .s = s };
    defer o.deinit();
    const zeros: [64]f32 = @splat(0);
    const x = try o.own(try api.newData(&zeros, &.{ 1, 64 }, .float32));
    const p = try pick(s, x, 4, 0, 256, 4);
    const pg = try o.own(p.groups);
    const pr = try o.own(p.rows);
    const pk = try o.own(p.keep);
    try api.evalAll(&.{ pg, pr, pk });
}

// ── tests ────────────────────────────────────────────────────────────────────────────────────────

const testing = std.testing;
const hy4_rope = @import("hy4_rope.zig");

const gauss_period = 32749;
var gauss_base: [gauss_period]f32 = undefined;
var gauss_ready = false;

fn ensureGauss() []const f32 {
    if (!gauss_ready) {
        var r = std.Random.DefaultPrng.init(0x1d3c_5eeda11);
        const rnd = r.random();
        for (&gauss_base) |*d| d.* = @floatCast(rnd.floatNorm(f64));
        gauss_ready = true;
    }
    return &gauss_base;
}

fn randomArr(o: *Ops, shape: []const c_int, seed: u64, sc: f64) !Arr {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const v = try testing.allocator.alloc(f32, n);
    defer testing.allocator.free(v);
    const base = ensureGauss();
    const s: f32 = @floatCast(sc);
    var idx = @as(usize, @intCast((seed *% 997) % base.len));
    for (v) |*d| {
        d.* = base[idx] * s;
        idx += 1;
        if (idx == base.len) idx = 0;
    }
    return o.own(try api.newData(v.ptr, shape, .float32));
}

fn f32Bytes(a: Arr) ![]const u8 {
    return std.mem.sliceAsBytes(try api.data(f32, a));
}

fn bytesOf(o: *Ops, a: Arr) ![]const u8 {
    const c = try o.contiguous(a);
    try api.eval(c);
    return std.mem.sliceAsBytes(try api.data(f32, c));
}

test "hy4 index: a decode row's indexer scores with the query's and the pooled keys' rotations in the launch give the bytes of the two rope launches and the score kernel, at the release's 16 heads of 128 and the tiny's 4 of 32, one row and three, 1,024 to 3,750 groups" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const Case = struct { h: c_int, d: c_int, rope: c_int, g: c_int, t: c_int, image: bool = false };
    const cases = [_]Case{
        .{ .h = 16, .d = 128, .rope = 64, .g = 1024, .t = 1 },
        .{ .h = 16, .d = 128, .rope = 64, .g = 37, .t = 3, .image = true },
        .{ .h = 16, .d = 128, .rope = 64, .g = 3750, .t = 1 },
        .{ .h = 16, .d = 128, .rope = 64, .g = 1001, .t = 3 },
        .{ .h = 4, .d = 32, .rope = 16, .g = 150, .t = 1 },
        .{ .h = 4, .d = 32, .rope = 16, .g = 37, .t = 3 },
    };
    const ratio: c_int = 4;
    for (cases, 0..) |c, ci| {
        var o: Ops = .{ .s = es };
        defer o.deinit();
        const seed: u64 = 11 * ci + 3;
        // The query projection's rows, the pooled keys (rms-normed: unit scale) and the head weights.
        const q = try randomArr(&o, &.{ c.t, c.h * c.d }, seed, 0.6);
        const keys = try randomArr(&o, &.{ c.g, c.d }, seed + 1, 1);
        const w = try randomArr(&o, &.{ c.t, c.h }, seed + 2, 0.5);
        const scale = std.math.pow(f32, @floatFromInt(c.h * c.d), -0.5);
        // At and past each row's group the scores are -inf: the last row sits in the last group.
        const p0: c_int = ratio * c.g - c.t + 1;
        // The second pooled key starts inside this image; the queries are generated text.
        const rotary: Rotary = if (c.image) blk: {
            const coords = [3][8]i32{
                .{ 0, 1, 1, 1, 1, 1, 1, 4 },
                .{ 0, 1, 1, 1, 2, 2, 2, 4 },
                .{ 0, 1, 2, 3, 1, 2, 3, 4 },
            };
            break :blk .{ .table = try o.own(try api.newData(&coords, &.{ 3, 8 }, .int32)), .delta = -3 };
        } else .{};
        // The chain recallAt runs.
        const qv = try o.transpose(try o.reshape(q, &.{ c.t, c.h, c.d }), &.{ 1, 0, 2 });
        const qr = try o.own(try hy4_rope.mapped(es, qv, c.rope, 1e7, p0, 1, .float32, false, rotary));
        const qt = try o.contiguous(try o.transpose(qr, &.{ 1, 0, 2 }));
        const kr = try o.own(try hy4_rope.mapped(es, try o.reshape(keys, &.{ 1, c.g, c.d }), c.rope, 1e7, 0, ratio, .float32, false, rotary));
        const want = try o.own(try sparse.indexScores(es, qt, try o.reshape(kr, &.{ c.g, c.d }), w, scale, p0 - 1, @intCast(ratio)));
        try testing.expect(scoresApply(es, q, keys, c.h, c.rope));
        const before = api.engine.stats().dispatches;
        const got = try o.own(try scores(es, q, keys, w, c.h, c.rope, 1e7, scale, p0, ratio, rotary));
        try testing.expectEqual(@as(u64, 1), api.engine.stats().dispatches - before);
        try api.evalAll(&.{ want, got });
        try testing.expectEqualSlices(u8, try f32Bytes(want), try f32Bytes(got));
    }
}

/// Host scores [T, G]: ReLU of normal draws (many exact zeros, so ties), -inf at and past row t's own group.
fn pickScores(o: *Ops, t: c_int, g: c_int, p0: c_int, ratio: c_int, seed: u64) !Arr {
    const n: usize = @intCast(t * g);
    const v = try testing.allocator.alloc(f32, n);
    defer testing.allocator.free(v);
    const base = ensureGauss();
    var idx = @as(usize, @intCast((seed *% 997) % base.len));
    for (v, 0..) |*d, i| {
        const row: c_int = @intCast(i / @as(usize, @intCast(g)));
        const col: c_int = @intCast(i % @as(usize, @intCast(g)));
        d.* = if (col < @divTrunc(p0 + row, ratio)) @max(0, base[idx]) else -std.math.inf(f32);
        idx += 1;
        if (idx == base.len) idx = 0;
    }
    return o.own(try api.newData(v.ptr, &.{ t, g }, .float32));
}

/// An integer or bool array's values as f32 bytes: exact for the key rows (under 2^24) and the mask.
fn valueBytes(o: *Ops, a: Arr) ![]const u8 {
    return bytesOf(o, try o.cast(a, .float32));
}

test "hy4 index: a decode row's group picks written as their key rows and keep mask in the top-k launch give the bytes of the top-k, recallGroups and recalledRows, at the release's 511 of 1,024 to 3,750 groups and the tiny's 3, with ties, one row and three, 1,024 lanes and 256" {
    try api.requireGpu();
    const hy4_chain = @import("hy4_chain.zig");
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const tg_was = pick_tg;
    defer pick_tg = tg_was;
    // The widths this GPU grants, as a load finds them: one that grants fewer than 1,024 lanes runs the 256 alone.
    try probeTopk(es);
    const widest = pick_tg orelse sparse.shared().topk_tg;
    const Case = struct { g: c_int, k: c_int, t: c_int };
    const cases = [_]Case{ .{ .g = 1024, .k = 511, .t = 1 }, .{ .g = 3750, .k = 511, .t = 1 }, .{ .g = 1001, .k = 511, .t = 3 }, .{ .g = 37, .k = 3, .t = 3 } };
    const ratio: c_int = 4;
    for ([_]usize{ 1024, 256 }) |tg| for (cases, 0..) |c, ci| {
        if (tg > widest) continue;
        pick_tg = tg;
        var o: Ops = .{ .s = es };
        defer o.deinit();
        const p0: c_int = ratio * c.g - c.t + 1;
        const n = p0 + c.t;
        const scores_ = try pickScores(&o, c.t, c.g, p0, ratio, 5 * ci + tg);
        const order = try o.own(try sparse.topkIndicesSplit(es, scores_, @intCast(c.k), 1));
        const groups = try o.own(try hy4_chain.recallGroups(es, order, p0, ratio));
        const want = try hy4_chain.recalledRows(es, groups, p0, n, ratio);
        const wr = try o.own(want.rows);
        const wk = try o.own(want.keep);
        try testing.expect(pickApplies(es, scores_, c.k));
        const before = api.engine.stats().dispatches;
        const got = try pick(es, scores_, c.k, p0, n, ratio);
        const gg = try o.own(got.groups);
        const gr = try o.own(got.rows);
        const gk = try o.own(got.keep);
        try testing.expectEqual(@as(u64, 1), api.engine.stats().dispatches - before);
        try api.evalAll(&.{ groups, wr, wk, gg, gr, gk });
        try testing.expectEqualSlices(u8, try f32Bytes(groups), try f32Bytes(gg));
        try testing.expectEqualSlices(u32, try api.data(u32, wr), try api.data(u32, gr));
        try testing.expectEqualSlices(bool, try api.data(bool, wk), try api.data(bool, gk));
    };
}

test "hy4 index: wide prefill scores match sparse.indexScores byte for byte across release and tiny shapes" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const Case = struct { h: c_int, d: c_int, g: c_int, t: c_int };
    const cases = [_]Case{
        .{ .h = 16, .d = 128, .g = 1024, .t = 256 },
        .{ .h = 16, .d = 128, .g = 1001, .t = 37 },
        .{ .h = 4, .d = 32, .g = 150, .t = 19 },
        .{ .h = 32, .d = 32, .g = 70, .t = 11 },
    };
    const ratio: c_int = 4;
    for (cases, 0..) |c, ci| {
        var o: Ops = .{ .s = es };
        defer o.deinit();
        const seed: u64 = 101 * ci + 7;
        const q = try randomArr(&o, &.{ c.t, c.h, c.d }, seed, 0.6);
        const keys = try randomArr(&o, &.{ c.g, c.d }, seed + 1, 1);
        const w = try randomArr(&o, &.{ c.t, c.h }, seed + 2, 0.5);
        const scale = std.math.pow(f32, @floatFromInt(c.h * c.d), -0.5);
        const p0: c_int = ratio * c.g - c.t + 1;
        const want = try o.own(try sparse.indexScores(es, q, keys, w, scale, p0 - 1, @intCast(ratio)));
        try testing.expect(wideScoresApply(es, q, keys, w));
        const before = api.engine.stats().dispatches;
        const got = try o.own(try wideScores(es, q, keys, w, scale, p0 - 1, @intCast(ratio)));
        try testing.expectEqual(@as(u64, 1), api.engine.stats().dispatches - before);
        try api.evalAll(&.{ want, got });
        try testing.expectEqualSlices(u8, try f32Bytes(want), try f32Bytes(got));
    }
}

test "hy4 index: simdgroup_float8x8 wide prefill scores match wideScores to f32 rounding across release and tail shapes" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const Case = struct { h: c_int, d: c_int, g: c_int, t: c_int };
    const cases = [_]Case{
        .{ .h = 16, .d = 128, .g = 1024, .t = 256 },
        .{ .h = 16, .d = 128, .g = 1001, .t = 37 },
        .{ .h = 8, .d = 64, .g = 150, .t = 19 },
    };
    const ratio: c_int = 4;
    for (cases, 0..) |c, ci| {
        var o: Ops = .{ .s = es };
        defer o.deinit();
        const seed: u64 = 201 * ci + 13;
        const q = try randomArr(&o, &.{ c.t, c.h, c.d }, seed, 0.6);
        const keys = try randomArr(&o, &.{ c.g, c.d }, seed + 1, 1);
        const w = try randomArr(&o, &.{ c.t, c.h }, seed + 2, 0.5);
        const scale = std.math.pow(f32, @floatFromInt(c.h * c.d), -0.5);
        const p0: c_int = ratio * c.g - c.t + 1;
        const want = try o.own(try wideScores(es, q, keys, w, scale, p0 - 1, @intCast(ratio)));
        try testing.expect(wideScoresSgApply(es, q, keys, w));
        const before = api.engine.stats().dispatches;
        const got = try o.own(try wideScoresSg(es, q, keys, w, scale, p0 - 1, @intCast(ratio)));
        try testing.expectEqual(@as(u64, 1), api.engine.stats().dispatches - before);
        try api.evalAll(&.{ want, got });
        const n = api.size(want);
        const wp = (try api.data(f32, want))[0..n];
        const gp = (try api.data(f32, got))[0..n];
        var max_err: f32 = 0;
        for (wp, gp) |a, b| {
            if (std.math.isInf(a)) {
                try testing.expect(std.math.isInf(b) and (a < 0) == (b < 0));
            } else {
                const diff = @abs(a - b);
                if (diff > max_err) max_err = diff;
            }
        }
        try testing.expect(max_err < 1e-4);
    }
}

test "hy4 index: NAX wide prefill scores match wideScores within two-part F32 tolerance across release and tail shapes" {
    try api.requireGpu();
    if (!nax_gate.verifyQmmNaxAvailable()) return error.SkipZigTest;
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();
    const Case = struct { h: c_int, d: c_int, g: c_int, t: c_int, p0: ?c_int = null };
    const cases = [_]Case{
        .{ .h = 16, .d = 128, .g = 1024, .t = 256 },
        .{ .h = 16, .d = 128, .g = 1001, .t = 37 },
        .{ .h = 16, .d = 128, .g = 150, .t = 19 },
        // Single K-tile (`IHD == BK == 16`), odd `L` / `nb` tails, and all-masked (`max_seen == 0`) boundary.
        .{ .h = 16, .d = 16, .g = 1, .t = 1 },
        .{ .h = 16, .d = 16, .g = 63, .t = 7 },
        .{ .h = 16, .d = 16, .g = 65, .t = 9 },
        .{ .h = 16, .d = 128, .g = 65, .t = 3, .p0 = 0 },
    };
    const ratio: c_int = 4;
    for (cases, 0..) |c, ci| {
        var o: Ops = .{ .s = es };
        defer o.deinit();
        const seed: u64 = 301 * ci + 19;
        const q = try randomArr(&o, &.{ c.t, c.h, c.d }, seed, 0.6);
        const keys = try randomArr(&o, &.{ c.g, c.d }, seed + 1, 1);
        const w = try randomArr(&o, &.{ c.t, c.h }, seed + 2, 0.5);
        const scale = std.math.pow(f32, @floatFromInt(c.h * c.d), -0.5);
        const p0: c_int = c.p0 orelse (ratio * c.g - c.t + 1);
        const want = try o.own(try wideScores(es, q, keys, w, scale, p0 - 1, @intCast(ratio)));
        try testing.expect(wideScoresNaxApply(es, q, keys, w));
        // Non-NAX (`device.simdOnly()`) must bypass NAX cleanly.
        {
            const device = @import("sushi_trellis").device;
            const simd = device.withProfile(device.simdOnly());
            defer simd.end();
            try testing.expect(!wideScoresNaxApply(es, q, keys, w));
        }
        const before = api.engine.stats().dispatches;
        const got = try o.own(try wideScoresNax(es, q, keys, w, scale, p0 - 1, @intCast(ratio)));
        try testing.expectEqual(@as(u64, 1), api.engine.stats().dispatches - before);
        try api.evalAll(&.{ want, got });
        const n = api.size(want);
        const wp = (try api.data(f32, want))[0..n];
        const gp = (try api.data(f32, got))[0..n];
        var max_err: f32 = 0;
        var peak: f32 = 1e-30;
        for (wp, gp) |a, b| {
            if (std.math.isInf(a)) {
                try testing.expect(std.math.isInf(b) and (a < 0) == (b < 0));
            } else {
                const diff = @abs(a - b);
                if (diff > max_err) max_err = diff;
                if (@abs(a) > peak) peak = @abs(a);
            }
        }
        try testing.expect(max_err / peak < 1e-4);
    }
}

test "hy4 index: probeTopk succeeds on GPU and halves down from an oversized threadgroup width" {
    try api.requireGpu();
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const saved_topk = sparse.shared().topk_tg;
    const saved_pick = pick_tg;
    defer {
        sparse.shared().topk_tg = saved_topk;
        pick_tg = saved_pick;
    }
    sparse.shared().topk_tg = 2048;
    pick_tg = 2048;
    try probeTopk(es);
    try testing.expect(sparse.shared().topk_tg <= 1024 and sparse.shared().topk_tg >= 32);
    if (pick_tg) |pt| try testing.expect(pt <= 1024 and pt >= 32);
}

test "splithunt: hy4_index.pick with n == k must still emit own_group (sparse_select.TOPK_BODY early return bug)" {
    try api.requireGpu();
    const hy4_chain = @import("hy4_chain.zig");
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const es = api.stream();
    const scope = api.enter(es);
    defer scope.end();

    // hy4_forward.zig computes `take = @min(g.group_topk - 1, groups)`, so whenever
    // `groups <= group_topk - 1` (every prompt < 2,044 tokens on release Hy4), `g == k` (`n == K`).
    const g: c_int = 8;
    const k: c_int = 8;
    const t: c_int = 2;
    const ratio: c_int = 4;
    const p0: c_int = ratio * g - t + 1;
    const n_keys: c_int = p0 + t;

    var o: Ops = .{ .s = es };
    defer o.deinit();
    const scores_ = try pickScores(&o, t, g, p0, ratio, 0x517_1234);
    try testing.expect(pickApplies(es, scores_, k));

    const order = try o.own(try sparse.topkIndicesSplit(es, scores_, @intCast(k), 1));
    const want_groups = try o.own(try hy4_chain.recallGroups(es, order, p0, ratio));
    const want = try hy4_chain.recalledRows(es, want_groups, p0, n_keys, ratio);
    const want_r = try o.own(want.rows);
    const want_k = try o.own(want.keep);

    const got = try pick(es, scores_, k, p0, n_keys, ratio);
    const got_g = try o.own(got.groups);
    const got_r = try o.own(got.rows);
    const got_k = try o.own(got.keep);
    try api.evalAll(&.{ want_groups, want_r, want_k, got_g, got_r, got_k });

    try testing.expectEqualSlices(u8, try bytesOf(&o, want_groups), try bytesOf(&o, got_g));
    try testing.expectEqualSlices(u8, try valueBytes(&o, want_r), try valueBytes(&o, got_r));
    try testing.expectEqualSlices(u8, try valueBytes(&o, want_k), try valueBytes(&o, got_k));
}
