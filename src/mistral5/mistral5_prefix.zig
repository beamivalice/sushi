//! Detached checkpoints. GDP needs full state, attention only the committed row prefixes.
const std = @import("std");
const api = @import("../tensor/api.zig");
const trunk = @import("../trunk.zig");
const pc = @import("../prefix_cache.zig");
const disk = @import("../kv_disk_cache.zig");
const model = @import("mistral5_model.zig");
const native = @import("mistral5_state.zig");
const Allocator = std.mem.Allocator;
const Checkpoint = trunk.SSMCheckpoint;
const Hash = std.crypto.hash.sha2.Sha256;
pub const State = *model.Request;

pub fn checkpointsRequired(_: *const @import("../model.zig").ModelConfig) bool {
    return true;
}
pub const checkpoint_stride: usize = 4096;

pub fn requestCheckpointStride() usize {
    return checkpoint_stride;
}

pub fn requestCaptureStride() usize {
    return checkpoint_stride;
}

pub fn requestCaptureBackoff(_: u32, _: usize, _: usize) usize {
    return 0;
}

pub fn requestChunkEnd(pos: usize, prefix_len: usize, default_chunk: usize, grid: usize, offset: usize, _: bool) usize {
    const step = @min(prefix_len - pos, @max(default_chunk, 1));
    if (grid == 0) return pos + step;
    const next_grid = ((pos + offset) / grid + 1) * grid - offset;
    return @min(pos + step, next_grid);
}
// A detached point includes all historical rows. Keep one plus the incoming replacement.
pub fn checkpointMax(_: u32) u32 {
    return 1;
}

pub fn checkpointReserve(config: *const @import("../model.zig").ModelConfig, seq: u64, _: u64) u64 {
    if (seq == 0 or @import("../billing/policy.zig").launchCheckpointStride(config) == 0) return 0;
    const c = config.mistral5 orelse return 0;
    const head = config.stream_mtp_head and c.mtp != null;
    const last: u64 = if (head) @as(u64, c.dim) * 2 else 0;
    return 2 *| (native.bytesForConfig(&c, seq, head) +| last);
}

pub fn restorePointModel(_: *trunk.Trunk) bool {
    return true;
}
pub fn reset(r: State) void {
    r.reset();
}

fn count(r: State) usize {
    return @as(usize, r.spec.gdp_count) + r.spec.dsa_count + @as(usize, @intFromBool(r.mtp_enabled));
}

fn committed(pos: usize, i: usize, dsa_count: usize) usize {
    return if (i == dsa_count) pos -| 1 else pos;
}

fn captureRows(a: api.Arr, n: usize) !api.Arr {
    const view = try model.rows(a, 0, n);
    defer api.free(view);
    return api.copyOwned(view);
}

pub fn captureRequest(a: Allocator, r: State, pos: usize, _: api.Stream) !Checkpoint {
    if (pos == 0 or r.cache.pos != pos or r.verify != null) return error.Mistral5CachePositionMismatch;
    if (r.mtp_enabled and r.hidden.ctx == null) return error.Mistral5CheckpointMismatch;
    const gdp_n: usize = r.spec.gdp_count;
    const dsa_n: usize = r.spec.dsa_count;
    var cp: Checkpoint = .{ .pos = pos, .layers = try a.alloc(trunk.SSMCacheEntrySnapshot, count(r)) };
    @memset(cp.layers, .{ .conv_state = api.none, .ssm_state = api.none, .initialized = false });
    errdefer cp.deinit(a);
    for (r.cache.gdpConst(), cp.layers[0..gdp_n]) |g, *l| {
        if (g.cold) return error.Mistral5ColdLayer;
        l.conv_state = try api.copyOwned(g.hist);
        l.ssm_state = try api.copyOwned(g.state);
        l.initialized = true;
    }
    if (r.mtp_enabled) cp.layers[0].aux_state = try api.retain(r.hidden);
    for (cp.layers[gdp_n..], 0..) |*l, i| {
        const n = committed(pos, i, dsa_n);
        if (n == 0) continue;
        l.conv_state = try captureRows(r.cache.dsaConst()[i].kv, n);
        l.ssm_state = try captureRows(r.cache.dsaConst()[i].index, n);
        l.initialized = true;
    }
    return cp;
}

pub fn captureCheckpoint(a: Allocator, xfm: *trunk.Trunk, ctx: *const trunk.ForwardCtx, pos: usize, _: bool) !?Checkpoint {
    const m = try model.of(xfm);
    return try captureRequest(a, m.request(ctx), pos, m.s);
}

fn check(x: api.Arr, dt: api.Dtype, shape: []const c_int) !void {
    if (x.ctx == null or api.dtype(x) != dt or !std.mem.eql(c_int, api.getShape(x), shape)) return error.Mistral5CheckpointMismatch;
}

fn install(r: State, cp: *const Checkpoint) !void {
    if (cp.isReleased() or cp.pos == 0 or cp.pos > r.limit or cp.layers.len != count(r) or r.verify != null) return error.Mistral5CheckpointMismatch;
    try r.reserve(cp.pos);
    errdefer r.reset();
    const gdp_n: usize = r.spec.gdp_count;
    const dsa_n: usize = r.spec.dsa_count;
    for (r.cache.gdpSlice(), cp.layers[0..gdp_n]) |*g, l| {
        if (!l.initialized) return error.Mistral5CheckpointMismatch;
        try check(l.conv_state, .float32, api.getShape(g.hist));
        try check(l.ssm_state, .float32, api.getShape(g.state));
        try api.copyInto(g.hist, l.conv_state);
        try api.copyInto(g.state, l.ssm_state);
        g.cold = false;
    }
    for (cp.layers[gdp_n..], 0..) |l, i| {
        const n = committed(cp.pos, i, dsa_n);
        if (n == 0) continue;
        if (!l.initialized) return error.Mistral5CheckpointMismatch;
        try check(l.conv_state, .uint8, &.{ @intCast(n), r.cache.kvWidth(i) });
        try check(l.ssm_state, .uint8, &.{ @intCast(n), native.index_width });
        try model.copyRows(r.cache.dsaSlice()[i].kv, l.conv_state, n);
        try model.copyRows(r.cache.dsaSlice()[i].index, l.ssm_state, n);
    }
    if (r.mtp_enabled) {
        try check(cp.layers[0].aux_state, .bfloat16, &.{ 1, @intCast(r.dim) });
        try api.set(&r.hidden, cp.layers[0].aux_state);
    }
    r.cache.pos = cp.pos;
}

pub fn restoreEntry(_: *pc.HotPrefixCache, r: State, e: *pc.Entry, cap: usize, prompt: []const u32) !usize {
    const cps = e.ssm_checkpoints orelse return 0;
    const cp = pc.HotPrefixCache.highestCheckpointAtOrBelow(cps, @min(cap, prompt.len)) orelse return 0;
    if (cp.isReleased()) return 0;
    try install(r, cp);
    return cp.pos;
}

pub fn restoreDisk(hc: *pc.HotPrefixCache, d: *disk.DiskTier, r: State, target: *trunk.KVCache, ram: usize, ids: []const u32, tools: bool, media: disk.MediaLimits, _: ?pc.DflashTarget, s: api.Stream) ?pc.LookupResult {
    const match = d.bestHybridMatch(ids, tools, target.config, @intCast(ids.len), media) orelse return null;
    if (match.cp < ram +| disk.MIN_DISK_ADVANTAGE_TOKENS) return null;
    const old = target.step;
    var cp = d.restoreCheckpointInto(target, match.idx, match.cp, count(r), s) catch {
        target.step = old;
        return null;
    };
    defer cp.deinit(d.allocator);
    install(r, &cp) catch {
        target.step = old;
        return null;
    };
    target.step = cp.pos;
    hc.last_restored_disk_id = d.entries.items[match.idx].id;
    return .{ .matched = cp.pos, .full_match = false, .slot_owned = true };
}

pub fn stateDigest(r: State, h: *Hash, s: api.Stream) !void {
    const feed = @import("../restore_dump.zig").feedArray;
    h.update(std.mem.asBytes(&std.mem.nativeToLittle(u64, r.cache.pos)));
    if (r.cache.pos == 0) return;
    for (r.cache.gdpConst()) |g| {
        try feed(h, g.hist, s);
        try feed(h, g.state, s);
    }
    const dsa_n: usize = r.spec.dsa_count;
    for (r.cache.dsaConst(), 0..) |d, i| {
        const n = committed(r.cache.pos, i, dsa_n);
        if (n == 0) continue;
        for ([_]api.Arr{ d.kv, d.index }) |a| {
            const view = try model.rows(a, 0, n);
            defer api.free(view);
            try feed(h, view, s);
        }
    }
    if (r.mtp_enabled) {
        h.update(&.{@intFromBool(r.hidden.ctx != null)});
        if (r.hidden.ctx != null) try feed(h, r.hidden, s);
    }
}

test "mistral5 head cache trails the target by one token across prefix boundaries" {
    try std.testing.expectEqual(0, committed(1, 8, 8));
    try std.testing.expectEqual(4, committed(5, 8, 8));
    try std.testing.expectEqual(5, committed(5, 7, 8));
    try std.testing.expectEqual(0, committed(1, 12, 12));
    try std.testing.expectEqual(4, committed(5, 12, 12));
    try std.testing.expectEqual(5, committed(5, 11, 12));
}

test "mistral5 prefix digest tags absent MTP history after plain decode" {
    var r: model.Request = .{ .mtp_enabled = true, .plain_keep_hidden = false };
    r.cache.spec = .{ .gdp_count = 0, .dsa_count = 0 };
    r.cache.pos = 1;
    var actual = Hash.init(.{});
    try stateDigest(&r, &actual, api.stream());
    var expected = Hash.init(.{});
    expected.update(&.{ 1, 0, 0, 0, 0, 0, 0, 0, 0 });
    try std.testing.expectEqualSlices(u8, &expected.finalResult(), &actual.finalResult());
}
