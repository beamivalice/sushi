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

pub const disk_checkpoint_cap: u32 = @import("../arch/prefix_controller.zig").default_disk_checkpoint_cap;

pub fn setDiskGrownSpec(allocator: Allocator, config: *const @import("../model.zig").ModelConfig, d: *disk.DiskTier) !void {
    d.points_hold_state = true;
    const c = config.mistral5 orelse return;
    try setRowSpan(allocator, &c, d, @intCast(checkpoint_stride));
}

pub fn setRowSpan(allocator: Allocator, c: *const @import("mistral5_config.zig").Config, d: *disk.DiskTier, span: u32) !void {
    const gdp_n: usize = c.num_gdp_blocks;
    const dsa_n: usize = c.num_dsa_blocks;
    const divs = try allocator.alloc(u32, gdp_n + dsa_n);
    defer allocator.free(divs);
    @memset(divs[0..gdp_n], 0);
    @memset(divs[gdp_n..], 1);
    try d.setGrownSpec(span, divs, @import("mistral5_bill.zig").kvBytesPerToken(c));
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
    const id = d.entries.items[match.idx].id;
    target.step = cp.pos;
    hc.last_restored_disk_id = id;
    return .{ .matched = cp.pos, .full_match = false, .slot_owned = true, .disk_restore = .{ .id = id, .rows = @intCast(cp.pos) } };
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

test "mistral5 prefix: setDiskGrownSpec enables RAM, RAM+SSD, and SSD-only round-trips across grown segments" {
    try api.requireGpu();
    const t = std.testing;
    const a = t.allocator;
    const was = api.engine.enabled;
    api.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = api.stream();
    const scope = api.enter(s);
    defer scope.end();

    const spec: native.Spec = .{
        .gdp_count = 1,
        .dsa_count = 1,
        .gdp_heads = 1,
        .trunk_fp8_kv = true,
        .mtp_fp8_kv = false,
    };
    const dim: u32 = 4;

    var cfg: @import("../model.zig").ModelConfig = .{};
    cfg.mistral5 = try @import("mistral5_config.zig").Config.parseParamsJson(a, @import("mistral5_fixtures.zig").config);
    defer cfg.mistral5.?.deinit(a);

    var tmp = t.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const base = path_buf[0..try tmp.dir.realPath(t.io, &path_buf)];

    // Verify production setDiskGrownSpec marks points_hold_state and splits only trunk DSA layers.
    {
        var probe = try disk.DiskTier.init(a, t.io, base, "m5-spec-probe", 64 << 20, 128);
        defer probe.deinit();
        try setDiskGrownSpec(a, &cfg, &probe);
        try t.expect(probe.points_hold_state);
        const g = probe.grown orelse return error.TestExpectedGrown;
        try t.expectEqual(@as(u32, checkpoint_stride), g.span);
        try t.expectEqual(@as(usize, 40), g.divs.len);
        for (g.divs[0..32]) |dv| try t.expectEqual(@as(u32, 0), dv);
        for (g.divs[32..40]) |dv| try t.expectEqual(@as(u32, 1), dv);
        try t.expectEqual(@import("mistral5_bill.zig").kvBytesPerToken(&cfg.mistral5.?), g.row_bytes);
    }

    const max_len: usize = 740;
    var tokens: [max_len]u32 = undefined;
    for (&tokens, 0..) |*tok, i| tok.* = @intCast(1000 + i);

    var src = model.Request{ .spec = spec, .dim = dim, .mtp_enabled = true, .limit = 1024 };
    defer src.deinit();
    try src.reserve(max_len);
    // Populate deterministic GDP, trunk DSA, MTP DSA, and hidden state.
    {
        const g = &src.cache.gdpSlice()[0];
        const h_shape = api.getShape(g.hist);
        const s_shape = api.getShape(g.state);
        const h_n: usize = @intCast(h_shape[0] * h_shape[1]);
        const s_n: usize = @intCast(s_shape[0] * s_shape[1] * s_shape[2]);
        const h_data = try a.alloc(f32, h_n);
        defer a.free(h_data);
        for (h_data, 0..) |*v, i| v.* = @as(f32, @floatFromInt((i % 29) + 1)) * 0.25;
        const s_data = try a.alloc(f32, s_n);
        defer a.free(s_data);
        for (s_data, 0..) |*v, i| v.* = @as(f32, @floatFromInt((i % 31))) * 0.125 - 1.5;
        const h_arr = try api.newData(h_data.ptr, h_shape, .float32);
        defer api.free(h_arr);
        const s_arr = try api.newData(s_data.ptr, s_shape, .float32);
        defer api.free(s_arr);
        try api.copyInto(g.hist, h_arr);
        try api.copyInto(g.state, s_arr);
        g.cold = false;

        const kv0_w: usize = @intCast(native.fp8_kv_width);
        const kv1_w: usize = @intCast(native.bf16_kv_width);
        const idx_w: usize = @intCast(native.index_width);
        const kv0 = try a.alloc(u8, max_len * kv0_w);
        defer a.free(kv0);
        const idx0 = try a.alloc(u8, max_len * idx_w);
        defer a.free(idx0);
        const kv1 = try a.alloc(u8, max_len * kv1_w);
        defer a.free(kv1);
        const idx1 = try a.alloc(u8, max_len * idx_w);
        defer a.free(idx1);
        for (kv0, 0..) |*b, i| b.* = @truncate((i * 13 + 7) % 251);
        for (idx0, 0..) |*b, i| b.* = @truncate((i * 17 + 3) % 241);
        for (kv1, 0..) |*b, i| b.* = @truncate((i * 19 + 11) % 239);
        for (idx1, 0..) |*b, i| b.* = @truncate((i * 23 + 5) % 233);
        const kv0_a = try api.newData(kv0.ptr, &.{ max_len, native.fp8_kv_width }, .uint8);
        defer api.free(kv0_a);
        const idx0_a = try api.newData(idx0.ptr, &.{ max_len, native.index_width }, .uint8);
        defer api.free(idx0_a);
        const kv1_a = try api.newData(kv1.ptr, &.{ max_len, native.bf16_kv_width }, .uint8);
        defer api.free(kv1_a);
        const idx1_a = try api.newData(idx1.ptr, &.{ max_len, native.index_width }, .uint8);
        defer api.free(idx1_a);
        try model.copyRows(src.cache.dsaSlice()[0].kv, kv0_a, max_len);
        try model.copyRows(src.cache.dsaSlice()[0].index, idx0_a, max_len);
        try model.copyRows(src.cache.dsaSlice()[1].kv, kv1_a, max_len);
        try model.copyRows(src.cache.dsaSlice()[1].index, idx1_a, max_len);

        const hid_bf16 = [_]u16{ 0x3F00, 0xBF80, 0x4000, 0xBE80 };
        src.hidden = try api.newData(&hid_bf16, &.{ 1, 4 }, .bfloat16);
    }

    var empty_kv = try trunk.KVCache.init(a, 0);
    defer empty_kv.deinit();
    const test_divs = [_]u32{ 0, 1 };
    const trunk_row_bytes: u64 = @intCast(native.fp8_kv_width + native.index_width);

    // 1. RAM + SSD mode: RAM hit first, then flushDirtyEntries -> clear RAM -> SSD fallback hit.
    {
        var hc = pc.HotPrefixCache.initWithMem(a, 4, 64 << 20);
        hc.arrays_on = s;
        hc.disk = try disk.DiskTier.init(a, t.io, base, "m5-ram-ssd", 64 << 20, 128);
        defer hc.deinit();
        hc.disk.?.arrays_on = s;
        hc.disk.?.points_hold_state = true;
        try hc.disk.?.setGrownSpec(600, &test_divs, trunk_row_bytes);

        const pos: usize = 640;
        src.cache.pos = pos;
        empty_kv.step = pos;
        const cps = try a.alloc(Checkpoint, 1);
        cps[0] = try captureRequest(a, &src, pos, s);
        const st = try hc.commitWithMediaState(&empty_kv, tokens[0 .. pos + 1], false, 0, 0, null, cps, null, null, pos + 1);
        try t.expectEqual(pc.CommitStatus{ .ok = pos + 1 }, st);

        var want = Hash.init(.{});
        try stateDigest(&src, &want, s);
        const want_digest = want.finalResult();

        // RAM hit via lookupImpl.
        {
            var dst = model.Request{ .spec = spec, .dim = dim, .mtp_enabled = true, .limit = 1024 };
            defer dst.deinit();
            var dst_kv = try trunk.KVCache.init(a, 0);
            defer dst_kv.deinit();
            var offset: usize = 0;
            const res = try hc.lookupImpl(&dst_kv, &offset, @import("../arch/prefix.zig").recurrent("mistral5", &dst), s, tokens[0 .. pos + 1], false, 0, null, &.{}, null, null, null, false, &.{}, .whole);
            try t.expectEqual(pos, res.matched);
            try t.expectEqual(pos, dst_kv.step);
            try t.expectEqual(pos, offset);
            try t.expect(res.disk_restore == null);
            var got = Hash.init(.{});
            try stateDigest(&dst, &got, s);
            try t.expectEqualSlices(u8, &want_digest, &got.finalResult());
        }

        // Flush to SSD, evict RAM, then verify SSD hit via lookupImpl.
        hc.flushDirtyEntries(s, "evict");
        try t.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
        hc.evictAtNoSpill(0, "test");
        try t.expectEqual(@as(usize, 0), hc.entryCount());
        {
            var dst = model.Request{ .spec = spec, .dim = dim, .mtp_enabled = true, .limit = 1024 };
            defer dst.deinit();
            var dst_kv = try trunk.KVCache.init(a, 0);
            defer dst_kv.deinit();
            var offset: usize = 0;
            const res = try hc.lookupImpl(&dst_kv, &offset, @import("../arch/prefix.zig").recurrent("mistral5", &dst), s, tokens[0 .. pos + 1], false, 0, null, &.{}, null, null, null, false, &.{}, .whole);
            try t.expectEqual(pos, res.matched);
            try t.expectEqual(pos, dst_kv.step);
            try t.expectEqual(pos, offset);
            try t.expect(res.disk_restore != null);
            var got = Hash.init(.{});
            try stateDigest(&dst, &got, s);
            try t.expectEqualSlices(u8, &want_digest, &got.finalResult());
        }
    }

    // 2. SSD-only HotPrefixCache (ram_enabled = false, 0-entry KVCache, background writer armed):
    // commit -> flush -> restoreDisk covering k=0 (pos=550), exact boundary k=1 (pos=600, empty trunk
    // tail + 599-row MTP DSA), and tail k=1 (pos=720).
    var hc = pc.HotPrefixCache.initWithMem(a, 0, 0);
    hc.arrays_on = s;
    hc.disk = try disk.DiskTier.init(a, t.io, base, "m5-ssd-only", 64 << 20, 128);
    defer hc.deinit();
    hc.disk.?.arrays_on = s;
    hc.disk.?.points_hold_state = true;
    hc.disk.?.enableBackgroundWriter();
    try hc.disk.?.setGrownSpec(600, &test_divs, trunk_row_bytes);

    var restored_disk: ?disk.RestoredRows = null;
    for ([_]usize{ 550, 600, 720 }) |pos| {
        src.cache.pos = pos;
        empty_kv.step = pos;
        const cps = try a.alloc(Checkpoint, 1);
        cps[0] = try captureRequest(a, &src, pos, s);

        hc.commit_restored = restored_disk;
        const st = try hc.commitWithMediaState(&empty_kv, tokens[0 .. pos + 1], false, 0, 0, null, cps, null, null, pos + 1);
        try t.expectEqual(pc.CommitStatus{ .disk_only = pos + 1 }, st);
        hc.flushPendingDisk(s);
        hc.disk.?.drainWriter();
        try t.expectEqual(@as(usize, 1), hc.disk.?.entryCount());

        var dst = model.Request{ .spec = spec, .dim = dim, .mtp_enabled = true, .limit = 1024 };
        defer dst.deinit();
        var dst_kv = try trunk.KVCache.init(a, 0);
        defer dst_kv.deinit();

        const res = restoreDisk(&hc, &hc.disk.?, &dst, &dst_kv, 0, tokens[0 .. pos + 1], false, .{}, null, s) orelse return error.TestExpectedRestore;
        try t.expectEqual(pos, res.matched);
        try t.expectEqual(pos, dst_kv.step);
        try t.expect(res.disk_restore != null);
        try t.expectEqual(@as(u32, @intCast(pos)), res.disk_restore.?.rows);
        restored_disk = res.disk_restore;

        var want = Hash.init(.{});
        var got = Hash.init(.{});
        try stateDigest(&src, &want, s);
        try stateDigest(&dst, &got, s);
        try t.expectEqualSlices(u8, &want.finalResult(), &got.finalResult());
    }
    try t.expectEqual(@as(usize, 1), hc.disk.?.entries.items[0].grown.len);
}
