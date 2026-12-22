//! Shared test helpers for the SSD prefix cache test suite.

const std = @import("std");
const testing = std.testing;
const mlx = @import("tensor.zig");
const kv_cache = @import("kv_cache.zig");
const ssm_cache = @import("ssm_cache.zig");
const fixtures = @import("kv_disk_cache_fixtures_test.zig");
const write_stats = @import("disk_write_stats.zig");
const kv_disk_fs = @import("kv_disk_fs.zig");
const safetensors = @import("safetensors.zig");
const disk = @import("kv_disk_cache.zig");

const KVCache = kv_cache.KVCache;
const DiskTier = disk.DiskTier;
pub const SSMCacheEntry = fixtures.SSMCacheEntry;
pub const fillCache = fixtures.fillCache;
pub const cacheValueAt = fixtures.cacheValueAt;
pub const cacheBufValueAt = fixtures.cacheBufValueAt;
pub const tmpRoot = fixtures.tmpRoot;
pub const conv_shape = fixtures.conv_shape;
pub const ssm_shape = fixtures.ssm_shape;
pub const makeArange = fixtures.makeArange;
pub const ssmArrVal = fixtures.ssmArrVal;
pub const buildHybridEntries = fixtures.buildHybridEntries;
pub const freeHybridEntries = fixtures.freeHybridEntries;
pub const ShareToks = fixtures.ShareToks;
pub const chunkShareTokens = fixtures.chunkShareTokens;


pub const grow_divs = [_]u32{ 0, 2, 4, 0 };
pub const grow_span: u32 = 128;
/// Bytes a token adds across those rows: (4 + 2) f32 columns over 2 tokens, and again over 4.
pub const grow_row_bytes: u64 = 18;

/// A restore point at `pos` as an append-only store gives it: the rows are the same numbers in every point, so a
/// shorter point's rows are a prefix of a longer one's; the fixed arrays differ per position.
pub fn growCheckpoint(s: mlx.mlx_stream, pos: usize) !ssm_cache.SSMCheckpoint {
    const layers = try testing.allocator.alloc(ssm_cache.SSMCacheEntrySnapshot, 4);
    const r1: c_int = @intCast(pos / 2);
    const r2: c_int = @intCast(pos / 4);
    const base: f64 = @floatFromInt(pos * 100);
    layers[0] = .{ .conv_state = makeArange(s, &[_]c_int{ 8, 4 }, base), .ssm_state = mlx.mlx_array_new(), .initialized = true };
    layers[1] = .{ .conv_state = makeArange(s, &[_]c_int{ r1, 4 }, 0), .ssm_state = makeArange(s, &[_]c_int{ r1, 2 }, 500_000), .initialized = true };
    layers[2] = .{ .conv_state = makeArange(s, &[_]c_int{ r2, 4 }, 0), .ssm_state = makeArange(s, &[_]c_int{ r2, 2 }, 500_000), .initialized = true };
    layers[3] = .{ .conv_state = makeArange(s, &[_]c_int{ 3, 2 }, base + 7), .ssm_state = mlx.mlx_array_new(), .initialized = true };
    return .{ .pos = pos, .layers = layers };
}

pub fn expectSameArray(want: mlx.mlx_array, got: mlx.mlx_array) !void {
    if (want.ctx == null) {
        try testing.expect(got.ctx == null or mlx.mlx_array_size(got) == 0);
        return;
    }
    try testing.expect(got.ctx != null);
    try mlx.check(mlx.mlx_array_eval(want));
    try mlx.check(mlx.mlx_array_eval(got));
    try testing.expectEqualSlices(c_int, mlx.getShape(want), mlx.getShape(got));
    try testing.expectEqual(mlx.mlx_array_dtype(want), mlx.mlx_array_dtype(got));
    try testing.expectEqualSlices(u8, safetensors.bytesOf(want).?, safetensors.bytesOf(got).?);
}

/// Loads the restore point at `pos` of entry `id` and checks it holds exactly the arrays `growCheckpoint` builds.
pub fn expectGrowPoint(tier: *DiskTier, id: u64, pos: u32, s: mlx.mlx_stream) !void {
    var want = try growCheckpoint(s, pos);
    defer want.deinit(testing.allocator);
    var got = try tier.loadSsmFile(id, pos, 4);
    defer got.deinit(testing.allocator);
    for (want.layers, got.layers) |w, g| {
        try expectSameArray(w.conv_state, g.conv_state);
        try expectSameArray(w.ssm_state, g.ssm_state);
    }
}

pub fn commitGrowPoints(tier: *DiskTier, cache: *const KVCache, tokens: []const u32, positions: []const usize, s: mlx.mlx_stream) !void {
    const cps = try testing.allocator.alloc(ssm_cache.SSMCheckpoint, positions.len);
    defer testing.allocator.free(cps);
    for (cps, positions) |*cp, p| cp.* = try growCheckpoint(s, p);
    defer for (cps) |*cp| cp.deinit(testing.allocator);
    _ = try tier.appendCommit(cache.entries, cache.step, cache.config, tokens, false, cps, s);
}

pub fn growTier(io: std.Io, base: []const u8, fp: []const u8, split: bool, writer: bool) !DiskTier {
    var tier = try DiskTier.init(testing.allocator, io, base, fp, 0, 128);
    errdefer tier.deinit();
    tier.cp_thin = .min_span_recency;
    tier.ssm_max_per_entry = 160;
    if (split) try tier.setGrownSpec(grow_span, &grow_divs, grow_row_bytes);
    if (writer) tier.enableBackgroundWriter();
    return tier;
}

pub fn growFileSize(tier: *const DiskTier, alloc_path: []const u8, id: u64, name: []const u8) ?u64 {
    const path = std.fmt.allocPrint(testing.allocator, "{s}/e{d}/{s}", .{ alloc_path, id, name }) catch return null;
    defer testing.allocator.free(path);
    return kv_disk_fs.testSize(tier.io, path);
}


pub fn wroteKind(tier: *const DiskTier, kind: write_stats.Kind) u64 {
    return tier.stats.snapshot().written[@backingInt(kind)];
}

pub fn sumBytes(items: []const u64) u64 {
    var n: u64 = 0;
    for (items) |b| n += b;
    return n;
}

/// The bytes the layer appended to its packs, journal and snapshot, the pages it punched since included; 0 on plain
/// files.
pub fn appendedOf(tier: *DiskTier) u64 {
    const v = tier.fs.vfs;
    var punched: u64 = 0;
    var it = v.packs.valueIterator();
    while (it.next()) |p| punched += p.holes;
    return v.physicalBytes() + punched;
}

