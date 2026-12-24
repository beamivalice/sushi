//! Zero-MLX tests for Hy4.1-flash vision (`hy4_vision`, `hy4_encode_plan`, `hy4_media`),
//! `VisionStages` leak-safety (#1446), and `vision_emb_cache` LRU hit/miss integration.
const std = @import("std");
const testing = std.testing;
const api = @import("../tensor/api.zig");
const matmul = @import("../tensor/matmul.zig");
const vision_emb_cache = @import("../vision_emb_cache.zig");
const hy4_config = @import("hy4_config.zig");
const hy4_vision = @import("hy4_vision.zig");
const hy4_encode_plan = @import("hy4_encode_plan.zig");
const hy4_media = @import("hy4_media.zig");

test "hy4 vision: fillPositionsGrid SIMD matches scalar bit-for-bit" {
    const a = testing.allocator;
    const scalar = struct {
        fn run(edge: u32, ys: []const hy4_vision.Tap, xs: []const hy4_vision.Tap, idx: []u32, wts: []f32) void {
            const n = ys.len * xs.len;
            for (0..ys.len) |i| for (0..xs.len) |j| {
                const p = i * xs.len + j;
                const y = ys[i];
                const x = xs[j];
                const corners = [4][2]u32{ .{ y.lo, x.lo }, .{ y.lo, x.hi }, .{ y.hi, x.lo }, .{ y.hi, x.hi } };
                const weights = [4]f32{ (1 - y.t) * (1 - x.t), (1 - y.t) * x.t, y.t * (1 - x.t), y.t * x.t };
                for (corners, weights, 0..) |c, wt, k| {
                    idx[k * n + p] = 1 + c[0] * edge + c[1];
                    wts[k * n + p] = wt;
                }
            };
        }
    }.run;

    const Case = struct { edge: u32, gh: u32, gw: u32 };
    for ([_]Case{
        .{ .edge = 16, .gh = 0, .gw = 8 },
        .{ .edge = 16, .gh = 1, .gw = 1 },
        .{ .edge = 16, .gh = 3, .gw = 7 },
        .{ .edge = 16, .gh = 8, .gw = 8 },
        .{ .edge = 32, .gh = 11, .gw = 17 },
        .{ .edge = 32, .gh = 15, .gw = 31 },
    }) |c| {
        const ys = try hy4_vision.axis(a, c.gh, c.edge);
        defer a.free(ys);
        const xs = try hy4_vision.axis(a, c.gw, c.edge);
        defer a.free(xs);
        const n = @as(usize, c.gh) * c.gw;
        const want_i = try a.alloc(u32, 4 * n);
        defer a.free(want_i);
        const want_w = try a.alloc(f32, 4 * n);
        defer a.free(want_w);
        const got_i = try a.alloc(u32, 4 * n);
        defer a.free(got_i);
        const got_w = try a.alloc(f32, 4 * n);
        defer a.free(got_w);
        scalar(c.edge, ys, xs, want_i, want_w);
        try hy4_vision.fillPositionsGrid(a, c.edge, ys, xs, got_i, got_w);
        try testing.expectEqualSlices(u32, want_i, got_i);
        try testing.expectEqualSlices(u8, std.mem.sliceAsBytes(want_w), std.mem.sliceAsBytes(got_w));
    }
}

test "hy4 vision: positionEdge validates class-token plus square grid" {
    try testing.expectEqual(@as(?u32, null), hy4_vision.positionEdge(0));
    try testing.expectEqual(@as(?u32, null), hy4_vision.positionEdge(1));
    try testing.expectEqual(@as(?u32, null), hy4_vision.positionEdge(10));
    try testing.expectEqual(@as(?u32, 32), hy4_vision.positionEdge(32 * 32 + 1));
    try testing.expectEqual(@as(?u32, 64), hy4_vision.positionEdge(64 * 64 + 1));
}

test "hy4 vision: encodeHeldBytes accounts for BF16 split-K NAX partials and matches empty grid" {
    const v: hy4_config.Vision = .{
        .hidden = 1152,
        .inter = 4304,
        .heads = 16,
        .layers = 27,
        .patch = 16,
        .merge = 2,
        .out_hidden = 3072,
    };
    try testing.expectEqual(@as(u64, 0), try hy4_vision.encodeHeldBytes(v, 64, 0, 0));
    const held = try hy4_vision.encodeHeldBytes(v, hy4_vision.attn_query_rows, 32, 32);
    const parts = matmul.splitKNaxPartialsBytesMost(64, 3072, 1152 * 4);
    try testing.expect(held >= parts);
    try testing.expect(held > 0);
}

test "hy4 vision: Stages clear resets handles safely without double-free (#1446)" {
    var slots = [_]api.Arr{ api.empty(), api.empty() };
    var st: hy4_vision.Stages = .{ .embed = api.empty(), .blocks = &slots };
    st.clear();
    try testing.expect(st.embed == null);
    for (st.blocks) |b| try testing.expect(b.ctx == null);
    st.deinit();
    st.deinit();
}

test "hy4 vision: imageRows and media probeGrids cover all cell classes" {
    try testing.expectEqual(@as(usize, 4 * (6 + 1)), hy4_media.imageRows(2, 8, 12));
    var c = try hy4_config.parseText(hy4_config.release_file);
    _ = &c;
    const v = c.vision.?;
    var t: hy4_vision.Tower = undefined;
    t.v = v;
    t.attn_rows = hy4_vision.attn_query_rows;
    const m = v.merge;
    const most: u64 = 1024;
    const grids = try hy4_encode_plan.probeGrids(testing.allocator, &t, most);
    defer testing.allocator.free(grids);
    try testing.expect(grids.len > 0);
    for (grids) |g| {
        try testing.expect(@as(u64, g.h) * g.w <= most);
        try testing.expectEqual(@as(u32, 0), g.h % m);
        try testing.expectEqual(@as(u32, 0), g.w % m);
    }
    var seen_vec = false;
    var seen_max = false;
    for (grids) |g| {
        if (g.w == m and g.h / m == 1) seen_vec = true;
        if (@as(u64, g.h) * g.w == most) seen_max = true;
    }
    try testing.expect(seen_vec and seen_max);
}

test "hy4 vision: vision_emb_cache LRU hit, miss, and content-key separation" {
    var cache = vision_emb_cache.VisionEmbCache.init(testing.allocator, 1024 * 1024);
    defer cache.deinit();
    const px_a = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    const px_b = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 9 };
    const k_a = vision_emb_cache.keyDecoded(16, 16, &px_a);
    const k_b = vision_emb_cache.keyDecoded(16, 16, &px_b);
    const k_enc = vision_emb_cache.keyEncoded(16, 16, &px_a);
    try testing.expect(!std.mem.eql(u8, &k_a, &k_b));
    try testing.expect(!std.mem.eql(u8, &k_a, &k_enc));
    try testing.expect(cache.get(k_a) == null);

    const payload = [_]u8{ 0x10, 0x20, 0x30, 0x40 };
    cache.putCopy(k_a, 1, 1, 10, &payload);
    const hit = cache.get(k_a) orelse return error.ExpectedCacheHit;
    try testing.expectEqual(@as(u32, 1), hit.rows);
    try testing.expectEqualSlices(u8, &payload, hit.bytes);
    try testing.expect(cache.get(k_b) == null);
    try testing.expect(cache.get(k_enc) == null);
}
