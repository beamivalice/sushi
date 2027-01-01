const trunk_mod = @import("../trunk.zig");
const KVCache = trunk_mod.KVCache;
const SSMCheckpoint = trunk_mod.SSMCheckpoint;
const dsv41_model = @import("dsv41_model.zig");
const dsv41_snapshot = @import("dsv41_snapshot.zig");
const dsv41_model_test = @import("dsv41_model_test.zig");
const dsv41_prefix = @import("dsv41_prefix.zig");
const mlx_ops = @import("../tensor_ops.zig");
const kv_disk_cache = @import("../kv_disk_cache.zig");
const kv_disk_fs = @import("../kv_disk_fs.zig");
const disk_placement = @import("../disk_placement.zig");
const kv_quant = @import("../kv_quant.zig");
const mlx = @import("../tensor.zig");
const model_mod = @import("../model.zig");
const model_parse = @import("../model_parse.zig");
const model_weights = @import("../model_weights.zig");
const ssmCheckpointBytes = trunk_mod.ssmCheckpointBytes;
const std = @import("std");
const prefix_arch = @import("../arch/prefix.zig");
const testing = std.testing;
const pc = @import("../prefix_cache.zig");
const expectError = @import("../test_expect.zig").expectError;

const Dsv41Net = struct {
    m: *dsv41_model.Model,
    ids: []u32,
    fx: model_weights.Weights,

    fn load(self: *Dsv41Net) !void {
        const dir = try dsv41_model_test.fixtureDir();
        self.fx = try dsv41_model_test.loadFixture(dir, "fixture_noqat.safetensors");
        errdefer self.fx.deinit();
        var sc = @import("dsv41_scope.zig").Scope.plain(testing.allocator, mlx.gpuStream());
        defer sc.deinit();
        self.ids = try dsv41_model_test.tokens(&sc, &self.fx);
        errdefer testing.allocator.free(self.ids);
        self.m = try dsv41_model_test.tinyModel(dir, .{ .act = .bfloat16, .dspark = true }, mlx.gpuStream());
    }

    fn deinit(self: *Dsv41Net) void {
        self.m.deinit();
        testing.allocator.free(self.ids);
        self.fx.deinit();
    }

    /// Prefills `tokens` in `chunks` from the request's current position, a checkpoint after each listed chunk.
    fn prefill(self: *Dsv41Net, tokens: []const u32, chunks: []const usize, at_start: usize, checkpoints: []const usize, cps: *std.ArrayList(SSMCheckpoint)) !void {
        var at = at_start;
        for (chunks, 0..) |n, i| {
            _ = mlx.mlx_array_free(try dsv41_model.extend(self.m, tokens[at .. at + n], .last));
            at += n;
            if (std.mem.indexOfScalar(usize, checkpoints, i) != null) try cps.append(testing.allocator, try dsv41_prefix.capture(testing.allocator, self.m, at));
        }
    }
};

fn dsv41Lookup(hc: *pc.HotPrefixCache, net: *Dsv41Net, prompt: []const u32) !pc.LookupResult {
    return dsv41LookupMedia(hc, net, prompt, 0, null);
}

fn dsv41LookupMedia(hc: *pc.HotPrefixCache, net: *Dsv41Net, prompt: []const u32, vision_key: u64, media_start: ?usize) !pc.LookupResult {
    var target = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
    defer target.deinit();
    var off: usize = 0;
    const res = try dsv41_prefix.lookupAndRestoreDsv41(hc, &target, &off, net.m, mlx.gpuStream(), prompt, false, vision_key, media_start, &.{}, null, false);
    try testing.expectEqual(res.matched, target.step);
    try testing.expectEqual(res.matched, (try dsv41_model.ensureState(net.m)).n);
    return res;
}

fn dsv41SsdOnlyCache(io: std.Io, base: []const u8, fp: []const u8) !pc.HotPrefixCache {
    var hc = pc.HotPrefixCache.initWithMem(testing.allocator, 0, 0);
    errdefer hc.deinit();
    hc.ssd_first = true;
    hc.hybrid = true;
    hc.cp_thin = .min_span_recency;
    hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base, fp, 0, 128);
    hc.disk.?.ssd_first = true;
    hc.disk.?.cp_thin = .min_span_recency;
    hc.disk.?.armTestSpace(256 << 30, 1 << 40);
    hc.disk.?.enableBackgroundWriter();
    return hc;
}

fn cloneCheckpointForTest(src: *const SSMCheckpoint) !SSMCheckpoint {
    const layers = try testing.allocator.alloc(trunk_mod.SSMCacheEntrySnapshot, src.layers.len);
    for (src.layers, layers) |l, *out| out.* = .{
        .conv_state = try trunk_mod.materializedOwnedCopy(mlx.gpuStream(), l.conv_state),
        .ssm_state = try trunk_mod.materializedOwnedCopy(mlx.gpuStream(), l.ssm_state),
        .initialized = true,
    };
    return .{ .pos = src.pos, .layers = layers };
}

fn expectCheckpointBits(want: *const SSMCheckpoint, got: *const SSMCheckpoint) !void {
    try testing.expectEqual(want.pos, got.pos);
    try testing.expectEqual(want.layers.len, got.layers.len);
    for (want.layers, got.layers) |a, b| {
        for ([_][2]mlx.mlx_array{ .{ a.conv_state, b.conv_state }, .{ a.ssm_state, b.ssm_state } }) |pair| {
            try testing.expectEqualSlices(c_int, mlx.getShape(pair[0]), mlx.getShape(pair[1]));
            try testing.expectEqual(mlx.mlx_array_dtype(pair[0]), mlx.mlx_array_dtype(pair[1]));
            try mlx_ops.expectArrayBits(pair[0], pair[1]);
        }
    }
}

fn dsv41LongPrompt(net: *const Dsv41Net, buf: []u32, shared_with: ?[]const u32, shared: usize) []const u32 {
    for (buf, 0..) |*t, i| t.* = if (shared_with != null and i < shared) shared_with.?[i] else net.ids[(i * 5 + 3) % net.ids.len];
    return buf;
}

/// `dsv41SsdOnlyCache` as the scheduler arms it: restore points split into a row store per entry, on a grid of `span` tokens.
fn dsv41SplitCache(io: std.Io, base: []const u8, fp: []const u8, net: *const Dsv41Net, span: u32) !pc.HotPrefixCache {
    var hc = try dsv41SsdOnlyCache(io, base, fp);
    errdefer hc.deinit();
    const divs = try dsv41_prefix.rowDivisors(testing.allocator, &net.m.cfg, true);
    defer testing.allocator.free(divs);
    hc.disk.?.ssm_max_per_entry = dsv41_prefix.disk_checkpoint_cap;
    try hc.disk.?.setGrownSpec(span, divs, net.m.cfg.stateBytesPerToken());
    return hc;
}

test "HotPrefixCache: shouldUse admits deepseek_v41 only with checkpoints (its state restores from them)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    var cfg = model_mod.ModelConfig{};
    cfg.model_type = "deepseek_v41";
    try testing.expect(!prefix_arch.shouldUse(&cfg, false));
    try testing.expect(prefix_arch.shouldUse(&cfg, true));
}

test "DeepSeek hot cache: an image prompt restores whole for its own images and only up to the image for others (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    const prompt = net.ids[0..30];
    var hc = pc.HotPrefixCache.init(testing.allocator, 4);
    defer hc.deinit();

    // The prompt holds an image from position 15; checkpoints sit at 12 (before it) and 20 (inside its span).
    dsv41_model.resetState(net.m);
    var cps: std.ArrayList(SSMCheckpoint) = .empty;
    try net.prefill(prompt, &.{ 12, 8, 10 }, 0, &.{ 0, 1 }, &cps);
    var cache = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
    cache.step = prompt.len;
    defer cache.deinit();
    const owned = try cps.toOwnedSlice(testing.allocator);
    const own_key: u64 = 0xdee5eec;
    try testing.expectEqual(pc.CommitStatus{ .ok = prompt.len }, try hc.commitWithMediaState(&cache, prompt, false, own_key, 0, 15, owned, null, prompt.len));

    // Another image under the same ids: equal ids do not make equal rows, so only the text before it is shared.
    const other = try dsv41LookupMedia(&hc, &net, prompt, own_key ^ 1, 15);
    try testing.expectEqual(@as(usize, 12), other.matched);
    // The same image shares the checkpoint inside its span.
    const same = try dsv41LookupMedia(&hc, &net, prompt, own_key, 15);
    try testing.expectEqual(@as(usize, 20), same.matched);
    // A text prompt with the same ids is no image prompt either.
    const text = try dsv41LookupMedia(&hc, &net, prompt, 0, null);
    try testing.expectEqual(@as(usize, 12), text.matched);
}

test "DeepSeek hot cache restores the highest checkpoint under the match and continues like a cold prefill (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    const first = net.ids[0..30];
    var hc = pc.HotPrefixCache.init(testing.allocator, 4);
    defer hc.deinit();

    // Turn one: chunks of 12, 8 and 10 with a checkpoint after the first two (positions 12 and 20).
    dsv41_model.resetState(net.m);
    var cps: std.ArrayList(SSMCheckpoint) = .empty;
    try net.prefill(first, &.{ 12, 8, 10 }, 0, &.{ 0, 1 }, &cps);
    var cache = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
    cache.step = first.len;
    defer cache.deinit();
    const owned = try cps.toOwnedSlice(testing.allocator);
    try testing.expectEqual(pc.CommitStatus{ .ok = first.len }, try hc.commitWithState(&cache, first, false, 0, owned, null));
    const e = &hc.entries.items[0];
    var billed: u64 = 0;
    for (e.ssm_checkpoints.?) |*cp| billed += ssmCheckpointBytes(cp);
    try testing.expect(billed > 0);
    try testing.expectEqual(billed, e.kv_bytes);
    try testing.expectEqual(e.kv_bytes, hc.current_kv_bytes);

    // Turn two shares the first 25 tokens and goes its own way: it restores at 20 and runs the same chunks as cold.
    var next: [40]u32 = undefined;
    @memcpy(next[0..25], first[0..25]);
    for (next[25..], 25..) |*t, i| t.* = (net.ids[i] + 1) % 90;
    const res = try dsv41Lookup(&hc, &net, &next);
    try testing.expectEqual(@as(usize, 20), res.matched);
    const warm = try dsv41_model.extend(net.m, next[20..], .all);
    defer _ = mlx.mlx_array_free(warm);
    var warm_cp = try dsv41_prefix.capture(testing.allocator, net.m, next.len);
    defer warm_cp.deinit(testing.allocator);

    dsv41_model.resetState(net.m);
    var cold_cps: std.ArrayList(SSMCheckpoint) = .empty;
    defer {
        for (cold_cps.items) |*cp| cp.deinit(testing.allocator);
        cold_cps.deinit(testing.allocator);
    }
    try net.prefill(&next, &.{ 12, 8 }, 0, &.{}, &cold_cps);
    const cold = try dsv41_model.extend(net.m, next[20..], .all);
    defer _ = mlx.mlx_array_free(cold);
    var cold_cp = try dsv41_prefix.capture(testing.allocator, net.m, next.len);
    defer cold_cp.deinit(testing.allocator);
    try mlx_ops.expectArrayBits(cold, warm);
    for (cold_cp.layers, warm_cp.layers) |a, b| {
        for ([_][2]mlx.mlx_array{ .{ a.conv_state, b.conv_state }, .{ a.ssm_state, b.ssm_state }, .{ a.aux_state, b.aux_state }, .{ a.qsa_pooled, b.qsa_pooled } }) |pair| {
            try testing.expectEqual(pair[0].ctx == null, pair[1].ctx == null);
            if (pair[0].ctx != null and mlx.mlx_array_size(pair[0]) > 0) try mlx_ops.expectArrayBits(pair[0], pair[1]);
        }
    }

    // A prompt that shares nothing restores nothing and leaves the model's state empty.
    var other: [20]u32 = undefined;
    for (&other) |*t| t.* = 90;
    try testing.expectEqual(@as(usize, 0), (try dsv41Lookup(&hc, &net, &other)).matched);
    // A prompt that diverges before the first checkpoint cannot use any.
    var early: [20]u32 = undefined;
    @memcpy(early[0..5], first[0..5]);
    for (early[5..]) |*t| t.* = 91;
    try testing.expectEqual(@as(usize, 0), (try dsv41Lookup(&hc, &net, &early)).matched);
}

test "DeepSeek hot cache bills the held checkpoints in its residency and gives them back on eviction (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    var hc = pc.HotPrefixCache.init(testing.allocator, 1);
    defer hc.deinit();
    var billed: [2]u64 = undefined;
    for (&billed, 0..) |*b, turn| {
        var prompt: [24]u32 = undefined;
        for (&prompt, 0..) |*t, i| t.* = (net.ids[i] + @as(u32, @intCast(turn)) * 7) % 90;
        dsv41_model.resetState(net.m);
        var cps: std.ArrayList(SSMCheckpoint) = .empty;
        try net.prefill(&prompt, &.{ 16, 8 }, 0, &.{ 0, 1 }, &cps);
        var cache = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
        defer cache.deinit();
        cache.step = prompt.len;
        _ = try hc.commitWithState(&cache, &prompt, false, 0, try cps.toOwnedSlice(testing.allocator), null);
        var held: u64 = 0;
        for (hc.entries.items) |*e| for (e.ssm_checkpoints.?) |*cp| {
            held += ssmCheckpointBytes(cp);
        };
        b.* = held;
        try testing.expect(held > 0);
        try testing.expectEqual(held, hc.residentBytes());
    }
    // The second turn shares nothing with the first, so the one-entry cache evicted it: only the second is billed.
    try testing.expectEqual(@as(usize, 1), hc.entryCount());
    try testing.expectEqual(billed[1], hc.residentBytes());
}

test "DeepSeek hot cache over its byte budget keeps the entry with fewer checkpoints, billed exactly (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    dsv41_model.resetState(net.m);
    var cps: std.ArrayList(SSMCheckpoint) = .empty;
    try net.prefill(net.ids[0..24], &.{ 8, 8, 8 }, 0, &.{ 0, 1, 2 }, &cps);
    // The tiny state is far shorter than the commit floor (256 tokens): relabel the positions, as the budget only reads bytes.
    for (cps.items, 0..) |*cp, i| cp.pos = 800 * (i + 1);
    const one = ssmCheckpointBytes(&cps.items[0]);
    var hc = pc.HotPrefixCache.initWithMem(testing.allocator, 4, one * 2 + one / 2);
    defer hc.deinit();
    hc.cp_thin = .min_span_recency;
    var tokens: [2400]u32 = undefined;
    for (&tokens, 0..) |*t, i| t.* = net.ids[i % net.ids.len];
    var cache = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
    defer cache.deinit();
    cache.step = tokens.len;
    _ = try hc.commitWithState(&cache, &tokens, false, 0, try cps.toOwnedSlice(testing.allocator), null);
    try testing.expectEqual(@as(usize, 1), hc.entryCount());
    try testing.expect(hc.residentBytes() <= one * 2 + one / 2);
    const e = &hc.entries.items[0];
    var sum: u64 = 0;
    for (e.ssm_checkpoints.?) |*cp| sum += ssmCheckpointBytes(cp);
    try testing.expectEqual(sum, e.kv_bytes);
    try testing.expectEqual(e.kv_bytes, hc.residentBytes());
}

test "DeepSeek SSD tier: a checkpoint written to disk reads back as the same bytes, and a restart restores it like a cold prefill (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    var first_buf: [700]u32 = undefined;
    const first = dsv41LongPrompt(&net, &first_buf, null, 0);
    var next_buf: [760]u32 = undefined;
    for (&next_buf, 0..) |*t, i| t.* = if (i < 650) first[i] else (net.ids[i % net.ids.len] + 1) % 90;
    const next: []const u32 = &next_buf;

    var want_512: SSMCheckpoint = undefined;
    {
        var hc = try dsv41SsdOnlyCache(io, base, "dsv41-ssd");
        defer hc.deinit();
        dsv41_model.resetState(net.m);
        var cps: std.ArrayList(SSMCheckpoint) = .empty;
        try net.prefill(first, &.{ 256, 256, 188 }, 0, &.{ 0, 1 }, &cps);
        // the in-RAM state at 512, kept for the byte comparison
        want_512 = try cloneCheckpointForTest(&cps.items[1]);
        var cache = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
        defer cache.deinit();
        cache.step = first.len;
        try dsv41_prefix.markRows(&cache, mlx.gpuStream());
        const status = try hc.commitWithState(&cache, first, false, 0, try cps.toOwnedSlice(testing.allocator), null);
        try testing.expectEqual(pc.CommitStatus{ .disk_only = first.len }, status);
        try testing.expectEqual(@as(usize, 0), hc.entryCount());
        hc.flushPendingDisk(s);
        hc.disk.?.drainWriter();
        try testing.expectEqual(@as(u64, 0), hc.disk.?.writeErrors());
        try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
    }
    defer want_512.deinit(testing.allocator);

    // A fresh tier on the same directory: nothing in RAM, the entry only on disk.
    var hc = try dsv41SsdOnlyCache(io, base, "dsv41-ssd");
    defer hc.deinit();
    dsv41_model.resetState(net.m);
    var target = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
    defer target.deinit();
    var moe: usize = 0;
    const res = try dsv41_prefix.lookupAndRestoreDsv41(&hc, &target, &moe, net.m, s, next, false, 0, null, &.{}, 9, false);
    try testing.expectEqual(@as(usize, 512), res.matched);
    try testing.expect(hc.last_restored_disk_id != null);
    try testing.expectEqual(@as(usize, 512), target.step);
    try testing.expectEqual(@as(usize, 512), (try dsv41_model.ensureState(net.m)).n);
    var got_512 = try dsv41_prefix.capture(testing.allocator, net.m, 512);
    defer got_512.deinit(testing.allocator);
    try expectCheckpointBits(&want_512, &got_512);

    const warm = try dsv41_model.extend(net.m, next[512..], .all);
    defer _ = mlx.mlx_array_free(warm);
    dsv41_model.resetState(net.m);
    var cold_cps: std.ArrayList(SSMCheckpoint) = .empty;
    defer {
        for (cold_cps.items) |*cp| cp.deinit(testing.allocator);
        cold_cps.deinit(testing.allocator);
    }
    try net.prefill(next, &.{ 256, 256 }, 0, &.{}, &cold_cps);
    const cold = try dsv41_model.extend(net.m, next[512..], .all);
    defer _ = mlx.mlx_array_free(cold);
    try mlx_ops.expectArrayBits(cold, warm);
}

test "DeepSeek SSD tier: restore points a prefill writes through leave RAM as they are taken and restore the same bytes (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    var first_buf: [700]u32 = undefined;
    const first = dsv41LongPrompt(&net, &first_buf, null, 0);
    var next_buf: [760]u32 = undefined;
    for (&next_buf, 0..) |*t, i| t.* = if (i < 650) first[i] else (net.ids[i % net.ids.len] + 1) % 90;
    const next: []const u32 = &next_buf;

    var want_512: SSMCheckpoint = undefined;
    {
        var hc = try dsv41SsdOnlyCache(io, base, "dsv41-wt");
        defer hc.deinit();
        dsv41_model.resetState(net.m);
        var cache = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
        defer cache.deinit();
        var cps: std.ArrayList(SSMCheckpoint) = .empty;
        var at: usize = 0;
        for ([_]usize{ 512, 188 }, 0..) |n, i| {
            _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, first[at .. at + n], .last));
            at += n;
            if (i != 0) continue;
            // The state at 512 as an owned copy, kept for the byte comparison.
            want_512 = try dsv41_prefix.capture(testing.allocator, net.m, at);
            _ = mlx.mlx_synchronize(s);
            var before: usize = 0;
            _ = mlx.mlx_get_active_memory(&before);
            try cps.append(testing.allocator, try dsv41_prefix.captureShared(testing.allocator, net.m, at));
            cache.step = at;
            dsv41_prefix.writeThroughDsv41(&hc, net.m, &cache, first[0..at], false, .{}, cps.items, .chunk);
            try testing.expect(cps.items[0].isReleased());
            _ = mlx.mlx_synchronize(s);
            var after: usize = 0;
            _ = mlx.mlx_get_active_memory(&after);
            // What the prefill still holds is the tier's row markers (a byte a token for keys and for values) and the point's
            // fixed arrays kept for the next turn's rollback, not the state. Metal rounds a small buffer up to the next
            // power of two, so a kept array may occupy twice its bytes.
            try testing.expect(after <= before + 2 * at + 2 * dsv41_prefix.liveOf(&hc).bytes());
        }
        cache.step = first.len;
        try dsv41_prefix.markRows(&cache, mlx.gpuStream());
        try testing.expectEqual(pc.CommitStatus{ .disk_only = first.len }, try hc.commitWithState(&cache, first, false, 0, try cps.toOwnedSlice(testing.allocator), null));
        hc.flushPendingDisk(s);
        hc.disk.?.drainWriter();
        try testing.expectEqual(@as(u64, 0), hc.disk.?.writeErrors());
        try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
    }
    defer want_512.deinit(testing.allocator);

    var hc = try dsv41SsdOnlyCache(io, base, "dsv41-wt");
    defer hc.deinit();
    dsv41_model.resetState(net.m);
    var target = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
    defer target.deinit();
    var moe: usize = 0;
    const res = try dsv41_prefix.lookupAndRestoreDsv41(&hc, &target, &moe, net.m, s, next, false, 0, null, &.{}, 9, false);
    try testing.expectEqual(@as(usize, 512), res.matched);
    var got_512 = try dsv41_prefix.capture(testing.allocator, net.m, 512);
    defer got_512.deinit(testing.allocator);
    try expectCheckpointBits(&want_512, &got_512);

    const warm = try dsv41_model.extend(net.m, next[512..], .all);
    defer _ = mlx.mlx_array_free(warm);
    dsv41_model.resetState(net.m);
    _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, next[0..512], .last));
    const cold = try dsv41_model.extend(net.m, next[512..], .all);
    defer _ = mlx.mlx_array_free(cold);
    try mlx_ops.expectArrayBits(cold, warm);
}

test "DeepSeek SSD tier split: the layers the tier treats as rows are the arrays a capture holds as rows (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    dsv41_model.resetState(net.m);
    var first_buf: [512]u32 = undefined;
    const first = dsv41LongPrompt(&net, &first_buf, null, 0);
    _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, first, .last));
    var cp = try dsv41_prefix.capture(testing.allocator, net.m, first.len);
    defer cp.deinit(testing.allocator);
    const divs = try dsv41_prefix.rowDivisors(testing.allocator, &net.m.cfg, true);
    defer testing.allocator.free(divs);
    try testing.expectEqual(cp.layers.len, divs.len);
    var rows_layers: usize = 0;
    for (cp.layers, divs) |l, d| for ([_]mlx.mlx_array{ l.conv_state, l.ssm_state }) |a| {
        const sh = mlx.getShape(a);
        if (d == 0) {
            // A fixed layer's arrays are never rows of a compressed history: either a ring or a placeholder.
            continue;
        }
        try testing.expectEqual(@as(usize, 2), sh.len);
        try testing.expectEqual(@as(c_int, @intCast(first.len / d)), sh[0]);
        rows_layers += 1;
    };
    try testing.expect(rows_layers > 0);
    // The window rings and DSpark windows are not rows.
    for (0..net.m.cfg.layers) |li| try testing.expectEqual(@as(u32, 0), divs[4 * li]);
    for (divs[4 * net.m.cfg.layers ..]) |d| try testing.expectEqual(@as(u32, 0), d);
}

test "DeepSeek SSD tier split: every restore point on the grid reads back the bytes a full capture holds, and a restore between two points prefills like cold (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    var first_buf: [700]u32 = undefined;
    const first = dsv41LongPrompt(&net, &first_buf, null, 0);
    // The next turn repeats 400 tokens: between the points at 384 and 512.
    var next_buf: [760]u32 = undefined;
    for (&next_buf, 0..) |*t, i| t.* = if (i < 400) first[i] else (net.ids[i % net.ids.len] + 1) % 90;
    const next: []const u32 = &next_buf;

    const points = [_]usize{ 128, 256, 384, 512, 700 };
    var want: [points.len]SSMCheckpoint = undefined;
    var made: usize = 0;
    defer for (want[0..made]) |*cp| cp.deinit(testing.allocator);
    {
        var hc = try dsv41SplitCache(io, base, "dsv41-split", &net, 128);
        defer hc.deinit();
        dsv41_model.resetState(net.m);
        var cps: std.ArrayList(SSMCheckpoint) = .empty;
        try net.prefill(first, &.{ 128, 128, 128, 128, 188 }, 0, &.{ 0, 1, 2, 3, 4 }, &cps);
        for (cps.items, 0..) |*cp, i| {
            want[i] = try cloneCheckpointForTest(cp);
            made += 1;
        }
        var cache = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
        defer cache.deinit();
        cache.step = first.len;
        try dsv41_prefix.markRows(&cache, mlx.gpuStream());
        try testing.expectEqual(pc.CommitStatus{ .disk_only = first.len }, try hc.commitWithState(&cache, first, false, 0, try cps.toOwnedSlice(testing.allocator), null));
        hc.flushPendingDisk(s);
        hc.disk.?.drainWriter();
        try testing.expectEqual(@as(u64, 0), hc.disk.?.writeErrors());
        const e = &hc.disk.?.entries.items[0];
        try testing.expectEqualSlices(u32, &.{ 128, 256, 384, 512, 700 }, e.ssm_positions);
        // 700 / 128 whole spans, stored once; the points past them keep the rest.
        try testing.expectEqual(@as(usize, 5), e.grown.len);
        // A point on the grid keeps its fixed arrays only: no bigger than the one before it plus the rings' share of a prompt end.
        try testing.expect(e.ssm_bytes[3] <= e.ssm_bytes[0]);
    }

    var hc = try dsv41SplitCache(io, base, "dsv41-split", &net, 128);
    defer hc.deinit();
    var target = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
    defer target.deinit();
    for (points, 0..) |p, i| {
        var one = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
        defer one.deinit();
        var got = try hc.disk.?.restoreCheckpointInto(&one, 0, @intCast(p), dsv41_prefix.snapshotLayers(net.m), s);
        defer got.deinit(testing.allocator);
        try expectCheckpointBits(&want[i], &got);
    }

    dsv41_model.resetState(net.m);
    var moe: usize = 0;
    const res = try dsv41_prefix.lookupAndRestoreDsv41(&hc, &target, &moe, net.m, s, next, false, 0, null, &.{}, 9, false);
    try testing.expectEqual(@as(usize, 384), res.matched);
    const warm = try dsv41_model.extend(net.m, next[384..], .all);
    defer _ = mlx.mlx_array_free(warm);
    dsv41_model.resetState(net.m);
    // Cold on the grid the points were taken on.
    for (0..3) |c| _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, next[c * 128 ..][0..128], .last));
    const cold = try dsv41_model.extend(net.m, next[384..], .all);
    defer _ = mlx.mlx_array_free(cold);
    try mlx_ops.expectArrayBits(cold, warm);
}

test "DeepSeek SSD tier split: a write-through prefill stages the points on the grid and keeps the others live, never copying rows past the store (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    var first_buf: [800]u32 = undefined;
    const first = dsv41LongPrompt(&net, &first_buf, null, 0);

    var hc = try dsv41SplitCache(io, base, "dsv41-split-wt", &net, 128);
    defer hc.deinit();
    dsv41_model.resetState(net.m);
    var cache = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
    defer cache.deinit();
    var cps: std.ArrayList(SSMCheckpoint) = .empty;
    defer {
        for (cps.items) |*cp| cp.deinit(testing.allocator);
        cps.deinit(testing.allocator);
    }
    var at: usize = 0;
    var seen_ssm: usize = 0;
    var seen_grown: usize = 0;
    // Under the tier's floor nothing is written, so the first point is at 512. 700 is off the 128-token grid.
    for ([_]usize{ 512, 188, 68 }, 0..) |n, step| {
        _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, first[at .. at + n], .last));
        at += n;
        try cps.append(testing.allocator, try dsv41_prefix.captureShared(testing.allocator, net.m, at));
        cache.step = at;
        const before = hc.disk.?.point_bytes_written;
        dsv41_prefix.writeThroughDsv41(&hc, net.m, &cache, first[0..at], false, .{}, cps.items, .chunk);
        hc.disk.?.drainWriter();
        try testing.expect(cps.items[cps.items.len - 1].isReleased());
        // Every point is kept for the next turn's rollback, staged or not.
        try testing.expectEqual(at, dsv41_prefix.liveOf(&hc).points.items[dsv41_prefix.liveOf(&hc).points.items.len - 1].pos);
        if (step == 1) {
            try testing.expectEqual(before, hc.disk.?.point_bytes_written);
            try testing.expectEqual(@as(usize, 1), hc.disk.?.entries.items[0].ssm_positions.len);
            continue;
        }
        const e = &hc.disk.?.entries.items[0];
        // What the call reports is what the entry's files gained: the new point and the new segments.
        var gained: u64 = 0;
        for (e.ssm_bytes[seen_ssm..]) |b| gained += b;
        for (e.grown[seen_grown..]) |b| gained += b;
        try testing.expectEqual(gained, hc.disk.?.point_bytes_written - before);
        // The first point stores four spans; the one at 768 the two past them, and its file keeps no rows of its own.
        try testing.expectEqual(@as(usize, if (step == 0) 4 else 2), e.grown.len - seen_grown);
        seen_ssm = e.ssm_bytes.len;
        seen_grown = e.grown.len;
    }
    const e = &hc.disk.?.entries.items[0];
    try testing.expectEqualSlices(u32, &.{ 512, 768 }, e.ssm_positions);
    try testing.expectEqual(e.ssm_bytes[0], e.ssm_bytes[1]);
}

test "DeepSeek SSD tier split: a request with no record stages its prompt's end off the grid and no chunk's point off it (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    const io = std.testing.io;
    const a = testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    var first_buf: [800]u32 = undefined;
    const first = dsv41LongPrompt(&net, &first_buf, null, 0);
    var hc = try dsv41SplitCache(io, base, "dsv41-split-tip", &net, 128);
    defer hc.deinit();
    // A load that joins rows with no seat set: the request keeps no record.
    net.m.serves_rows = true;
    defer net.m.serves_rows = false;
    var req: dsv41_model.Request = .{};
    defer req.deinit();
    const lent = dsv41_model.lend(net.m, &req);
    defer lent.end();
    var cache = try KVCache.initWithConfig(a, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
    defer cache.deinit();
    var at: usize = 0;
    const Step = struct { rows: usize, stage: @import("../live_points.zig").Stage, written: bool };
    // 512 is on the 128-token grid, 700 off it: a chunk that ends there writes nothing, the prompt's end its tip.
    for ([_]Step{ .{ .rows = 512, .stage = .chunk, .written = true }, .{ .rows = 188, .stage = .chunk, .written = false }, .{ .rows = 0, .stage = .prompt_end, .written = true } }) |step| {
        if (step.rows > 0) _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, first[at .. at + step.rows], .last));
        at += step.rows;
        var cps = [1]SSMCheckpoint{try dsv41_prefix.captureShared(a, net.m, at)};
        defer cps[0].deinit(a);
        cache.step = at;
        const before = hc.disk.?.point_bytes_written;
        dsv41_prefix.writeThroughDsv41(&hc, net.m, &cache, first[0..at], false, .{}, &cps, step.stage);
        hc.disk.?.drainWriter();
        try testing.expect(cps[0].isReleased());
        try testing.expectEqual(step.written, hc.disk.?.point_bytes_written != before);
        try testing.expectEqual(@as(usize, 0), dsv41_prefix.liveOf(&hc).points.items.len);
    }
    try testing.expectEqualSlices(u32, &.{ 512, 700 }, hc.disk.?.entries.items[0].ssm_positions);
}

test "DeepSeek SSD tier: a write-through whose rows cannot be marked drops its shared points, so the next forward copies no store (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    var first_buf: [800]u32 = undefined;
    const first = dsv41LongPrompt(&net, &first_buf, null, 0);

    var hc = try dsv41SplitCache(io, base, "dsv41-unmarked", &net, 128);
    defer hc.deinit();
    dsv41_model.resetState(net.m);
    var cache = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
    defer cache.deinit();
    _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, first[0..512], .last));
    var cps = [1]SSMCheckpoint{try dsv41_prefix.captureShared(testing.allocator, net.m, 512)};
    defer cps[0].deinit(testing.allocator);
    cache.step = 512;
    mlx.fault.arm(1);
    dsv41_prefix.writeThroughDsv41(&hc, net.m, &cache, first[0..512], false, .{}, &cps, .chunk);
    const fired = mlx.fault.didFire();
    mlx.fault.disarm();
    try testing.expect(fired);
    try testing.expectEqual(@as(usize, 0), hc.disk.?.entries.items.len);
    try testing.expect(cps[0].isReleased());
}

test "DeepSeek SSD tier split: an heir that restored from its donor links the donor's row segments, restores a full capture's bytes and outlives the donor (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    var first_buf: [700]u32 = undefined;
    const first = dsv41LongPrompt(&net, &first_buf, null, 0);
    // The next turn repeats 400 tokens and goes its own way: the spans to 384 are the donor's rows.
    var next_buf: [760]u32 = undefined;
    for (&next_buf, 0..) |*t, i| t.* = if (i < 400) first[i] else (net.ids[i % net.ids.len] + 1) % 90;
    const next: []const u32 = &next_buf;

    var want: [2]SSMCheckpoint = undefined;
    var made: usize = 0;
    defer for (want[0..made]) |*cp| cp.deinit(testing.allocator);
    {
        var hc = try dsv41SplitCache(io, base, "dsv41-heir", &net, 128);
        defer hc.deinit();
        dsv41_model.resetState(net.m);
        var cps: std.ArrayList(SSMCheckpoint) = .empty;
        try net.prefill(first, &.{ 128, 128, 128, 128, 188 }, 0, &.{ 0, 1, 2, 3, 4 }, &cps);
        var cache = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
        defer cache.deinit();
        cache.step = first.len;
        try dsv41_prefix.markRows(&cache, mlx.gpuStream());
        _ = try hc.commitWithState(&cache, first, false, 0, try cps.toOwnedSlice(testing.allocator), null);
        hc.flushPendingDisk(s);
        hc.disk.?.drainWriter();
        try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());

        // The heir's prefill takes the donor's point at 384 and writes the points behind it through.
        var target = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
        defer target.deinit();
        var moe: usize = 0;
        const res = try dsv41_prefix.lookupAndRestoreDsv41(&hc, &target, &moe, net.m, s, next, false, 0, null, &.{}, 9, false);
        try testing.expectEqual(@as(usize, 384), res.matched);
        var at: usize = 384;
        for ([_]usize{ 128, 128 }, 0..) |n, i| {
            _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, next[at .. at + n], .last));
            at += n;
            want[i] = try dsv41_prefix.capture(testing.allocator, net.m, at);
            made += 1;
            var one = [1]SSMCheckpoint{try dsv41_prefix.captureShared(testing.allocator, net.m, at)};
            defer one[0].deinit(testing.allocator);
            cache.step = at;
            dsv41_prefix.writeThroughDsv41(&hc, net.m, &cache, next[0..at], false, .{}, &one, .chunk);
        }
        hc.disk.?.drainWriter();
        try testing.expectEqual(@as(u64, 0), hc.disk.?.writeErrors());
        try testing.expectEqual(@as(usize, 2), hc.disk.?.entryCount());
        const heir = &hc.disk.?.entries.items[1];
        try testing.expectEqualSlices(u32, &.{ 512, 640 }, heir.ssm_positions);
        try testing.expectEqual(@as(u32, 3), heir.inherited_grown);
        try testing.expectEqual(@as(usize, 5), heir.grown.len);
    }

    // The donor's directory goes; a fresh tier restores each of the heir's points from what the heir kept.
    var donor_dir_buf: [128]u8 = undefined;
    {
        var hc = try dsv41SplitCache(io, base, "dsv41-heir", &net, 128);
        defer hc.deinit();
        const donor_dir = try std.fmt.bufPrint(&donor_dir_buf, "dsv41-heir/e{d}", .{hc.disk.?.entries.items[0].id});
        kv_disk_fs.testDeleteTreeAt(io, base, donor_dir);
    }
    var hc = try dsv41SplitCache(io, base, "dsv41-heir", &net, 128);
    defer hc.deinit();
    try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
    for (want, [_]usize{ 512, 640 }) |w, p| {
        var one = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
        defer one.deinit();
        var got = try hc.disk.?.restoreCheckpointInto(&one, 0, @intCast(p), dsv41_prefix.snapshotLayers(net.m), s);
        defer got.deinit(testing.allocator);
        try expectCheckpointBits(&w, &got);
    }
}

test "DeepSeek SSD tier split: an heir that restored mid-span and recomputed rows up to the divergence stores its own rows there and restores its live state's bytes (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    var first_buf: [700]u32 = undefined;
    const first = dsv41LongPrompt(&net, &first_buf, null, 0);
    // The next turn repeats 400 tokens, but the donor has no point at 384: the heir restores at 256 and
    // recomputes 256..400 itself, on chunks the donor never used.
    var next_buf: [760]u32 = undefined;
    for (&next_buf, 0..) |*t, i| t.* = if (i < 400) first[i] else (net.ids[i % net.ids.len] + 1) % 90;
    const next: []const u32 = &next_buf;

    var want: [2]SSMCheckpoint = undefined;
    var made: usize = 0;
    defer for (want[0..made]) |*cp| cp.deinit(testing.allocator);
    {
        var hc = try dsv41SplitCache(io, base, "dsv41-heir-mid", &net, 128);
        defer hc.deinit();
        dsv41_model.resetState(net.m);
        var cps: std.ArrayList(SSMCheckpoint) = .empty;
        try net.prefill(first, &.{ 128, 128, 256, 188 }, 0, &.{ 0, 1, 2, 3 }, &cps);
        var cache = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
        defer cache.deinit();
        cache.step = first.len;
        try dsv41_prefix.markRows(&cache, mlx.gpuStream());
        _ = try hc.commitWithState(&cache, first, false, 0, try cps.toOwnedSlice(testing.allocator), null);
        hc.flushPendingDisk(s);
        hc.disk.?.drainWriter();

        var target = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
        defer target.deinit();
        var moe: usize = 0;
        const res = try dsv41_prefix.lookupAndRestoreDsv41(&hc, &target, &moe, net.m, s, next, false, 0, null, &.{}, 9, false);
        try testing.expectEqual(@as(usize, 256), res.matched);
        var at: usize = 256;
        for ([_]usize{ 90, 38, 128, 128 }) |n| {
            _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, next[at .. at + n], .last));
            at += n;
            if (at % 128 != 0 or at < kv_disk_cache.MIN_PERSIST_TOKENS) continue;
            want[made] = try dsv41_prefix.capture(testing.allocator, net.m, at);
            made += 1;
            var one = [1]SSMCheckpoint{try dsv41_prefix.captureShared(testing.allocator, net.m, at)};
            defer one[0].deinit(testing.allocator);
            cache.step = at;
            dsv41_prefix.writeThroughDsv41(&hc, net.m, &cache, next[0..at], false, .{}, &one, .chunk);
        }
        hc.disk.?.drainWriter();
        try testing.expectEqual(@as(usize, 2), hc.disk.?.entryCount());
        const heir = &hc.disk.?.entries.items[1];
        try testing.expectEqualSlices(u32, &.{ 512, 640 }, heir.ssm_positions);
        // Spans 1 and 2 (to 256) are the donor's rows; span 3 holds rows the heir computed.
        try testing.expectEqual(@as(u32, 2), heir.inherited_grown);
    }
    var hc = try dsv41SplitCache(io, base, "dsv41-heir-mid", &net, 128);
    defer hc.deinit();
    // The donor holds its own state at 512 as well; the heir's entry is the one that must give its live state back.
    for (want) |w| {
        var one = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
        defer one.deinit();
        var got = try hc.disk.?.restoreCheckpointInto(&one, 1, @intCast(w.pos), dsv41_prefix.snapshotLayers(net.m), s);
        defer got.deinit(testing.allocator);
        try expectCheckpointBits(&w, &got);
    }
}

test "DeepSeek decode point: a restore point taken mid-decode serves the next turn from RAM and from an SSD file, like cold on the same grid (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    const first_len = 600;
    var first_buf: [first_len]u32 = undefined;
    const first = dsv41LongPrompt(&net, &first_buf, null, 0);
    // The turn generates 40 tokens one forward at a time; the thought ends after 24 and the reply goes on to 40.
    var gen: [40]u32 = undefined;
    for (&gen, 0..) |*t, i| t.* = (net.ids[(i * 7 + 1) % net.ids.len] + 3) % 90;
    const point = first_len + 24;
    // The next turn re-renders the thought, then goes its own way.
    var next_buf: [point + 60]u32 = undefined;
    @memcpy(next_buf[0..first_len], first);
    @memcpy(next_buf[first_len..point], gen[0..24]);
    for (next_buf[point..], point..) |*t, i| t.* = (net.ids[i % net.ids.len] + 1) % 90;
    const next: []const u32 = &next_buf;

    var want_point: SSMCheckpoint = undefined;
    var ram = pc.HotPrefixCache.init(testing.allocator, 4);
    defer ram.deinit();
    {
        var hc = try dsv41SsdOnlyCache(io, base, "dsv41-decode");
        defer hc.deinit();
        dsv41_model.resetState(net.m);
        var cache = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
        defer cache.deinit();
        var cps: std.ArrayList(SSMCheckpoint) = .empty;
        _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, first[0..512], .last));
        try cps.append(testing.allocator, try dsv41_prefix.captureShared(testing.allocator, net.m, 512));
        cache.step = 512;
        dsv41_prefix.writeThroughDsv41(&hc, net.m, &cache, first[0..512], false, .{}, cps.items, .chunk);
        try testing.expect(cps.items[0].isReleased());
        _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, first[512..], .last));
        for (gen[0..24]) |t| _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, &.{t}, .last));

        cache.step = point;
        var tokens: [point]u32 = undefined;
        @memcpy(tokens[0..first_len], first);
        @memcpy(tokens[first_len..], gen[0..24]);
        want_point = try dsv41_prefix.capture(testing.allocator, net.m, point);
        // The RAM tier gets the same point as an owned copy.
        var ram_cache = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
        defer ram_cache.deinit();
        ram_cache.step = point;
        const ram_cps = try testing.allocator.alloc(SSMCheckpoint, 1);
        ram_cps[0] = try dsv41_prefix.capture(testing.allocator, net.m, point);
        try testing.expectEqual(pc.CommitStatus{ .ok = point }, try ram.commitWithState(&ram_cache, &tokens, false, 0, ram_cps, null));

        try dsv41_prefix.writeDecodePointDsv41(&hc, &cache, net.m, &tokens, false, .{});
        // The writer has the state; the request goes on decoding from where it stood.
        for (gen[24..]) |t| _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, &.{t}, .last));

        cache.step = first_len + gen.len;
        var all: [first_len + 40]u32 = undefined;
        @memcpy(all[0..first_len], first);
        @memcpy(all[first_len..], &gen);
        try dsv41_prefix.markRows(&cache, mlx.gpuStream());
        // The end-of-request commit hands over the prefill's released point and adds none of its own.
        try testing.expectEqual(pc.CommitStatus{ .disk_only = all.len }, try hc.commitWithState(&cache, &all, false, 0, try cps.toOwnedSlice(testing.allocator), null));
        hc.flushPendingDisk(s);
        hc.disk.?.drainWriter();
        try testing.expectEqual(@as(u64, 0), hc.disk.?.writeErrors());
        try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
        const e = &hc.disk.?.entries.items[0];
        try testing.expectEqualSlices(u32, &.{ 512, point }, e.ssm_positions);
    }
    defer want_point.deinit(testing.allocator);

    // The cold run replays turn one's forwards up to the point, then the suffix.
    dsv41_model.resetState(net.m);
    _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, first[0..512], .last));
    _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, first[512..], .last));
    for (gen[0..24]) |t| _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, &.{t}, .last));
    const cold = try dsv41_model.extend(net.m, next[point..], .all);
    defer _ = mlx.mlx_array_free(cold);

    // From RAM: the point is the highest under the match, and the suffix runs like cold.
    const from_ram = try dsv41Lookup(&ram, &net, next);
    try testing.expectEqual(point, from_ram.matched);
    const ram_warm = try dsv41_model.extend(net.m, next[point..], .all);
    defer _ = mlx.mlx_array_free(ram_warm);
    try mlx_ops.expectArrayBits(cold, ram_warm);

    // From the file, by a tier that never saw it written.
    var hc = try dsv41SsdOnlyCache(io, base, "dsv41-decode");
    defer hc.deinit();
    dsv41_model.resetState(net.m);
    var target = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
    defer target.deinit();
    var moe: usize = 0;
    const res = try dsv41_prefix.lookupAndRestoreDsv41(&hc, &target, &moe, net.m, s, next, false, 0, null, &.{}, 9, false);
    try testing.expectEqual(point, res.matched);
    try testing.expect(hc.last_restored_disk_id != null);
    var got_point = try dsv41_prefix.capture(testing.allocator, net.m, point);
    defer got_point.deinit(testing.allocator);
    try expectCheckpointBits(&want_point, &got_point);
    const warm = try dsv41_model.extend(net.m, next[point..], .all);
    defer _ = mlx.mlx_array_free(warm);
    try mlx_ops.expectArrayBits(cold, warm);
}

const flush_first_len = 600;
const flush_prompt_end = 570;
const flush_thought = flush_first_len + 24;

/// One tools-style turn over a split tier: a grid point and the prompt-end point written through, 24 decoded tokens, a
/// thought point behind them, 16 more tokens, then the commit and the live record's publish. `want_*` are owned captures.
fn flushTurn(net: *Dsv41Net, hc: *pc.HotPrefixCache, first: []const u32, gen: []const u32, want_end: *SSMCheckpoint, want_thought: *SSMCheckpoint) !void {
    const s = mlx.gpuStream();
    dsv41_model.resetState(net.m);
    var cache = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
    defer cache.deinit();
    var cps: std.ArrayList(SSMCheckpoint) = .empty;
    var at: usize = 0;
    for ([_]usize{ 512, flush_prompt_end }) |point| {
        _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, first[at..point], .last));
        at = point;
        if (point == flush_prompt_end) want_end.* = try dsv41_prefix.capture(testing.allocator, net.m, point);
        try cps.append(testing.allocator, try dsv41_prefix.captureShared(testing.allocator, net.m, point));
        cache.step = point;
        dsv41_prefix.writeThroughDsv41(hc, net.m, &cache, first[0..point], false, .{}, cps.items, .chunk);
    }
    _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, first[at..], .last));
    for (gen[0..24]) |t| _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, &.{t}, .last));
    var tokens: [flush_thought]u32 = undefined;
    @memcpy(tokens[0..flush_first_len], first);
    @memcpy(tokens[flush_first_len..], gen[0..24]);
    cache.step = flush_thought;
    want_thought.* = try dsv41_prefix.capture(testing.allocator, net.m, flush_thought);
    try dsv41_prefix.writeDecodePointDsv41(hc, &cache, net.m, &tokens, false, .{});
    for (gen[24..]) |t| _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, &.{t}, .last));
    var all: [flush_first_len + 40]u32 = undefined;
    @memcpy(all[0..flush_first_len], first);
    @memcpy(all[flush_first_len..], gen);
    cache.step = all.len;
    try dsv41_prefix.markRows(&cache, mlx.gpuStream());
    _ = try hc.commitWithState(&cache, &all, false, 0, try cps.toOwnedSlice(testing.allocator), null);
    _ = try dsv41_prefix.publishLiveDsv41(hc, net.m, &all, false, .{}, cache.config);
    hc.flushPendingDisk(s);
    hc.disk.?.drainWriter();
}

fn flushTurnTokens(net: *const Dsv41Net, first_buf: *[flush_first_len]u32, gen: *[40]u32) []const u32 {
    const first = dsv41LongPrompt(net, first_buf, null, 0);
    for (gen, 0..) |*t, i| t.* = (net.ids[(i * 7 + 1) % net.ids.len] + 3) % 90;
    return first;
}

fn expectPointOnDisk(hc: *pc.HotPrefixCache, net: *Dsv41Net, want: *const SSMCheckpoint) !void {
    var one = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
    defer one.deinit();
    var got = try hc.disk.?.restoreCheckpointInto(&one, 0, @intCast(want.pos), dsv41_prefix.snapshotLayers(net.m), mlx.gpuStream());
    defer got.deinit(testing.allocator);
    try expectCheckpointBits(want, &got);
}

test "DeepSeek live flush: another conversation takes the model and every point of the first still stands on SSD, the earlier ones too, byte for byte (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    var first_buf: [flush_first_len]u32 = undefined;
    var gen: [40]u32 = undefined;
    const first = flushTurnTokens(&net, &first_buf, &gen);
    var other: [300]u32 = undefined;
    for (&other, 0..) |*t, i| t.* = (net.ids[(i * 3 + 1) % net.ids.len] + 11) % 90;
    try testing.expect(other[0] != first[0]);

    var want_end: SSMCheckpoint = undefined;
    var want_thought: SSMCheckpoint = undefined;
    {
        var hc = try dsv41SplitCache(io, base, "dsv41-flush", &net, 128);
        defer hc.deinit();
        try flushTurn(&net, &hc, first, &gen, &want_end, &want_thought);
        // Until the handover only the grid point is on SSD; the other two ride the live record.
        try testing.expectEqualSlices(u32, &.{512}, hc.disk.?.entries.items[0].ssm_positions);
        try testing.expectEqual(@as(usize, 3), dsv41_prefix.liveOf(&hc).points.items.len);
        const res = try dsv41Lookup(&hc, &net, &other);
        try testing.expectEqual(@as(usize, 0), res.matched);
        hc.disk.?.drainWriter();
        try testing.expectEqual(@as(u64, 0), hc.disk.?.writeErrors());
        try testing.expectEqualSlices(u32, &.{ 512, flush_prompt_end, flush_thought }, hc.disk.?.entries.items[0].ssm_positions);
    }
    defer want_end.deinit(testing.allocator);
    defer want_thought.deinit(testing.allocator);
    var hc = try dsv41SplitCache(io, base, "dsv41-flush", &net, 128);
    defer hc.deinit();
    try expectPointOnDisk(&hc, &net, &want_end);
    try expectPointOnDisk(&hc, &net, &want_thought);
}

test "DeepSeek live flush: a clean shutdown flushes the same points, and a crash leaves the grid point to restore from and continue like cold (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    var first_buf: [flush_first_len]u32 = undefined;
    var gen: [40]u32 = undefined;
    const first = flushTurnTokens(&net, &first_buf, &gen);
    var next_buf: [flush_first_len + 60]u32 = undefined;
    @memcpy(next_buf[0..flush_first_len], first);
    @memcpy(next_buf[flush_first_len..flush_thought], gen[0..24]);
    for (next_buf[flush_thought..], flush_thought..) |*t, i| t.* = (net.ids[i % net.ids.len] + 1) % 90;
    const next: []const u32 = &next_buf;

    var want_end: SSMCheckpoint = undefined;
    var want_thought: SSMCheckpoint = undefined;
    {
        // A crash: the process dies with the live record unflushed.
        var hc = try dsv41SplitCache(io, base, "dsv41-crash", &net, 128);
        defer hc.deinit();
        try flushTurn(&net, &hc, first, &gen, &want_end, &want_thought);
    }
    want_end.deinit(testing.allocator);
    want_thought.deinit(testing.allocator);
    {
        var hc = try dsv41SplitCache(io, base, "dsv41-crash", &net, 128);
        defer hc.deinit();
        try testing.expectEqualSlices(u32, &.{512}, hc.disk.?.entries.items[0].ssm_positions);
        dsv41_model.resetState(net.m);
        const res = try dsv41Lookup(&hc, &net, next);
        try testing.expectEqual(@as(usize, 512), res.matched);
        const warm = try dsv41_model.extend(net.m, next[512..], .all);
        defer _ = mlx.mlx_array_free(warm);
        dsv41_model.resetState(net.m);
        _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, next[0..512], .last));
        const cold = try dsv41_model.extend(net.m, next[512..], .all);
        defer _ = mlx.mlx_array_free(cold);
        try mlx_ops.expectArrayBits(cold, warm);
    }

    // A clean shutdown flushes first; the reboot restores the thought point.
    {
        var hc = try dsv41SplitCache(io, base, "dsv41-clean", &net, 128);
        defer hc.deinit();
        try flushTurn(&net, &hc, first, &gen, &want_end, &want_thought);
        dsv41_prefix.flushLiveDsv41(&hc, net.m, "shutdown");
        hc.disk.?.drainWriter();
    }
    defer want_end.deinit(testing.allocator);
    defer want_thought.deinit(testing.allocator);
    var hc = try dsv41SplitCache(io, base, "dsv41-clean", &net, 128);
    defer hc.deinit();
    dsv41_model.resetState(net.m);
    const res = try dsv41Lookup(&hc, &net, next);
    try testing.expectEqual(@as(usize, flush_thought), res.matched);
    try testing.expect(hc.last_restored_disk_id != null);
    var got = try dsv41_prefix.capture(testing.allocator, net.m, flush_thought);
    defer got.deinit(testing.allocator);
    try expectCheckpointBits(&want_thought, &got);
    try expectPointOnDisk(&hc, &net, &want_end);
}

test "DeepSeek live flush: a point inside generated tokens a later turn overwrote is dropped, and a replaced state is not flushed (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    var first_buf: [flush_first_len]u32 = undefined;
    var gen: [40]u32 = undefined;
    const first = flushTurnTokens(&net, &first_buf, &gen);
    // The next prompt keeps the generation to its 4th token, so it rolls back to the prompt end and the thought point goes.
    var next_buf: [flush_first_len + 50]u32 = undefined;
    @memcpy(next_buf[0..flush_first_len], first);
    @memcpy(next_buf[flush_first_len .. flush_first_len + 4], gen[0..4]);
    for (next_buf[flush_first_len + 4 ..], flush_first_len + 4..) |*t, i| t.* = (net.ids[i % net.ids.len] + 1) % 90;
    const next: []const u32 = &next_buf;

    var want_end: SSMCheckpoint = undefined;
    var want_thought: SSMCheckpoint = undefined;
    var hc = try dsv41SplitCache(io, base, "dsv41-drop", &net, 128);
    defer hc.deinit();
    try flushTurn(&net, &hc, first, &gen, &want_end, &want_thought);
    defer want_end.deinit(testing.allocator);
    defer want_thought.deinit(testing.allocator);
    var target = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
    defer target.deinit();
    var moe: usize = 0;
    const res = try dsv41_prefix.lookupAndRestoreDsv41(&hc, &target, &moe, net.m, s, next, false, 0, null, &.{}, 9, false);
    try testing.expectEqual(@as(usize, flush_prompt_end), res.matched);
    try testing.expect(hc.last_restored_live);
    // Rolling back below unflushed `flush_thought` flushed turn 1's tip to SSD before dropping it from `live.points`.
    for (dsv41_prefix.liveOf(&hc).points.items) |pt| try testing.expect(pt.pos <= flush_prompt_end);
    // The turn ends having generated over the old rows.
    _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, next[flush_prompt_end..], .last));
    _ = try dsv41_prefix.publishLiveDsv41(&hc, net.m, next, false, .{}, target.config);
    dsv41_prefix.flushLiveDsv41(&hc, net.m, "shutdown");
    hc.disk.?.drainWriter();
    // Turn 1's `flush_thought` was preserved on SSD before the overwrite, intact bit-for-bit, and never re-written with turn 2's rows.
    try expectPointOnDisk(&hc, &net, &want_thought);
    try expectPointOnDisk(&hc, &net, &want_end);

    // The state another conversation replaced has nothing to flush.
    const before = hc.disk.?.point_bytes_written;
    dsv41_model.resetState(net.m);
    dsv41_prefix.flushLiveDsv41(&hc, net.m, "shutdown");
    try testing.expectEqual(before, hc.disk.?.point_bytes_written);
}

test "DeepSeek live flush: an image conversation's live points reach SSD under its image key, so a restart restores them for that image only (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    var ids_buf: [flush_first_len]u32 = undefined;
    const ids = dsv41LongPrompt(&net, &ids_buf, null, 0);
    const image: pc.MediaStamp = .{ .key = 0xC3C3_C3C3_C3C3_C3C3, .start = 100 };
    const other_key: u64 = 0xD4D4_D4D4_D4D4_D4D4;

    // The prompt-end point is off the 128-token grid, so only the live record holds it until the shutdown flush.
    var want: SSMCheckpoint = undefined;
    {
        var hc = try dsv41SplitCache(io, base, "dsv41-media-flush", &net, 128);
        defer hc.deinit();
        dsv41_model.resetState(net.m);
        var cache = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
        defer cache.deinit();
        _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, ids[0..flush_prompt_end], .last));
        want = try dsv41_prefix.capture(testing.allocator, net.m, flush_prompt_end);
        var cps = [1]SSMCheckpoint{try dsv41_prefix.captureShared(testing.allocator, net.m, flush_prompt_end)};
        defer cps[0].deinit(testing.allocator);
        cache.step = flush_prompt_end;
        dsv41_prefix.writeThroughDsv41(&hc, net.m, &cache, ids[0..flush_prompt_end], false, image, &cps, .chunk);
        _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, ids[flush_prompt_end..], .last));
        _ = try dsv41_prefix.publishLiveDsv41(&hc, net.m, ids, false, image, cache.config);
        dsv41_prefix.flushLiveDsv41(&hc, net.m, "shutdown");
        hc.disk.?.drainWriter();
    }
    defer want.deinit(testing.allocator);
    var hc = try dsv41SplitCache(io, base, "dsv41-media-flush", &net, 128);
    defer hc.deinit();
    dsv41_model.resetState(net.m);
    try testing.expectEqual(@as(usize, 0), (try dsv41LookupMedia(&hc, &net, ids, other_key, image.start.?)).matched);
    dsv41_model.resetState(net.m);
    const res = try dsv41LookupMedia(&hc, &net, ids, image.key, image.start.?);
    try testing.expectEqual(@as(usize, flush_prompt_end), res.matched);
    var got = try dsv41_prefix.capture(testing.allocator, net.m, flush_prompt_end);
    defer got.deinit(testing.allocator);
    try expectCheckpointBits(&want, &got);
}

test "DeepSeek live rollback: the state rolled back to each kept point is a full capture of that point, byte for byte (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    const a = testing.allocator;
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    var turn_buf: [60]u32 = undefined;
    const turn = dsv41LongPrompt(&net, &turn_buf, null, 0);
    const marks = [_]usize{ 12, 20, 30 };

    var want: [marks.len]SSMCheckpoint = undefined;
    dsv41_model.resetState(net.m);
    var at: usize = 0;
    for (marks, &want) |mark, *w| {
        _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, turn[at..mark], .last));
        at = mark;
        w.* = try dsv41_prefix.capture(a, net.m, mark);
    }
    defer for (&want) |*w| w.deinit(a);

    for (marks, 0..) |target, t| {
        dsv41_model.resetState(net.m);
        var live: dsv41_prefix.Live = .{};
        defer live.deinit(a);
        at = 0;
        for (marks) |mark| {
            _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, turn[at..mark], .last));
            at = mark;
            var cp = try dsv41_prefix.capture(a, net.m, mark);
            defer cp.deinit(a);
            try live.keep(a, net.m, &cp, null);
        }
        _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, turn[at..45], .last));
        try live.publish(a, net.m, turn[0..45], false, 0, null);

        // The next prompt repeats the turn through the target and three tokens more, then goes its own way.
        var prompt: [50]u32 = undefined;
        @memcpy(prompt[0 .. target + 3], turn[0 .. target + 3]);
        for (prompt[target + 3 ..]) |*tok| tok.* = 91;
        const idx = try live.pick(net.m, &prompt, false, std.math.maxInt(u32)) orelse return error.TestUnexpectedResult;
        try testing.expectEqual(t, idx);
        try live.rollback(a, net.m, idx, &prompt);
        try testing.expectEqual(t + 1, live.points.items.len);
        // Open for the request, the turn up to the point still recorded.
        try testing.expect(live.open);
        try testing.expectEqualSlices(u32, turn[0..target], live.tokens);

        var got = try dsv41_prefix.capture(a, net.m, target);
        defer got.deinit(a);
        try expectCheckpointBits(&want[t], &got);
    }
}

test "DeepSeek live rollback: a prompt under the SSD tier's floor keeps its points live, and the same prompt sent again rolls back to them (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    var turn_buf: [60]u32 = undefined;
    const turn = dsv41LongPrompt(&net, &turn_buf, null, 0);

    var hc = try dsv41SsdOnlyCache(io, base, "dsv41-under-floor");
    defer hc.deinit();
    dsv41_model.resetState(net.m);
    var cache = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
    defer cache.deinit();
    var cps: std.ArrayList(SSMCheckpoint) = .empty;
    defer {
        for (cps.items) |*cp| cp.deinit(testing.allocator);
        cps.deinit(testing.allocator);
    }
    try net.prefill(turn, &.{ 30, 30 }, 0, &.{0}, &cps);
    cache.step = turn.len;
    dsv41_prefix.writeThroughDsv41(&hc, net.m, &cache, turn, false, .{}, cps.items, .chunk);
    // Under the floor nothing reaches the tier: the point stays for the commit.
    try testing.expect(!cps.items[0].isReleased());
    try testing.expectEqual(@as(usize, 0), hc.disk.?.entries.items.len);
    _ = try dsv41_prefix.publishLiveDsv41(&hc, net.m, turn, false, .{}, cache.config);

    const res = try dsv41Lookup(&hc, &net, turn);
    try testing.expectEqual(@as(usize, 30), res.matched);
    try testing.expect(hc.last_restored_live);
}

test "DeepSeek live rollback: only a state still standing for the same history serves, at a point the prompt shares (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    const a = testing.allocator;
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    var turn_buf: [40]u32 = undefined;
    const turn = dsv41LongPrompt(&net, &turn_buf, null, 0);
    var live: dsv41_prefix.Live = .{};
    defer live.deinit(a);
    dsv41_model.resetState(net.m);
    _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, turn[0..20], .last));
    var cp = try dsv41_prefix.capture(a, net.m, 20);
    defer cp.deinit(a);
    try live.keep(a, net.m, &cp, null);
    _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, turn[20..], .last));
    const max: usize = std.math.maxInt(u32);

    // A request is still running over the points: nothing to roll back to.
    try testing.expectEqual(@as(?usize, null), try live.pick(net.m, turn, false, max));
    try live.publish(a, net.m, turn, false, 0, null);
    try testing.expectEqual(@as(?usize, 0), try live.pick(net.m, turn[0..30], false, max));
    // The point is 20 tokens in: a prompt that leaves the turn earlier, or ends at it, or crosses an image, cannot use it.
    try testing.expectEqual(@as(?usize, null), try live.pick(net.m, turn[0..19], false, max));
    try testing.expectEqual(@as(?usize, null), try live.pick(net.m, turn[0..20], false, max));
    try testing.expectEqual(@as(?usize, null), try live.pick(net.m, turn[0..30], false, 19));
    // Tool metadata can change without changing the token history. A changed token before the point still rules it out.
    try testing.expectEqual(@as(?usize, 0), try live.pick(net.m, turn[0..30], true, max));
    var divergent = turn_buf;
    divergent[19] ^= 1;
    try testing.expectEqual(@as(?usize, null), try live.pick(net.m, divergent[0..30], true, max));
    // Rows past what the prompt's own state would hold are not billed.
    try testing.expect(try dsv41_snapshot.liveRowsFit(net.m, 40));
    // Another state took the model's place.
    dsv41_model.resetState(net.m);
    try testing.expectEqual(@as(?usize, null), try live.pick(net.m, turn[0..30], false, max));
}

test "DeepSeek live rollback: the same prompt sent again after a reply four times its length rolls back to its point, and the state then holds no rows past the prompt's own bill (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    const a = testing.allocator;
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    var turn_buf: [150]u32 = undefined;
    const turn = dsv41LongPrompt(&net, &turn_buf, null, 0);
    const prompt = turn[0..30];
    var live: dsv41_prefix.Live = .{};
    defer live.deinit(a);
    dsv41_model.resetState(net.m);
    _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, turn[0..20], .last));
    var cp = try dsv41_prefix.capture(a, net.m, 20);
    defer cp.deinit(a);
    try live.keep(a, net.m, &cp, null);
    _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, turn[20..30], .last));
    // The reply: 120 tokens past a 30-token prompt.
    for (0..12) |k| _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, turn[30 + 10 * k ..][0..10], .last));
    try live.publish(a, net.m, turn, false, 0, null);
    try testing.expect(!try dsv41_snapshot.liveRowsFit(net.m, prompt.len));

    const idx = try live.pick(net.m, prompt, false, std.math.maxInt(u32)) orelse return error.RegeneratePrefillsCold;
    try live.rollback(a, net.m, idx, prompt);
    try testing.expect(try dsv41_snapshot.liveRowsFit(net.m, prompt.len));
}

test "DeepSeek live rollback: a turn that diverges inside the last turn's generation rolls back to its deepest kept point and continues like an SSD restore (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    const first_len = 600;
    var first_buf: [first_len]u32 = undefined;
    const first = dsv41LongPrompt(&net, &first_buf, null, 0);
    var gen: [24]u32 = undefined;
    for (&gen, 0..) |*t, i| t.* = (net.ids[(i * 7 + 1) % net.ids.len] + 3) % 90;
    var all: [first_len + gen.len]u32 = undefined;
    @memcpy(all[0..first_len], first);
    @memcpy(all[first_len..], &gen);
    // The template re-renders the generation from its 10th token on.
    var next_buf: [first_len + 40]u32 = undefined;
    @memcpy(next_buf[0 .. first_len + 10], all[0 .. first_len + 10]);
    for (next_buf[first_len + 10 ..], first_len + 10..) |*t, i| t.* = (net.ids[i % net.ids.len] + 1) % 90;
    const next: []const u32 = &next_buf;
    const prompt_end = 570;

    var live_point: SSMCheckpoint = undefined;
    var live_end: SSMCheckpoint = undefined;
    var via_live: mlx.mlx_array = undefined;
    {
        var hc = try dsv41SsdOnlyCache(io, base, "dsv41-live");
        defer hc.deinit();
        dsv41_model.resetState(net.m);
        var cache = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
        defer cache.deinit();
        var cps: std.ArrayList(SSMCheckpoint) = .empty;
        var at: usize = 0;
        for ([_]usize{ 512, prompt_end }) |point| {
            _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, first[at..point], .last));
            at = point;
            try cps.append(testing.allocator, try dsv41_prefix.captureShared(testing.allocator, net.m, point));
            cache.step = point;
            dsv41_prefix.writeThroughDsv41(&hc, net.m, &cache, first[0..point], false, .{}, cps.items, .chunk);
        }
        _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, first[at..], .last));
        for (gen) |t| _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, &.{t}, .last));
        cache.step = all.len;
        try dsv41_prefix.markRows(&cache, mlx.gpuStream());
        _ = try hc.commitWithState(&cache, &all, false, 0, try cps.toOwnedSlice(testing.allocator), null);
        _ = try dsv41_prefix.publishLiveDsv41(&hc, net.m, &all, false, .{}, cache.config);
        hc.flushPendingDisk(s);
        hc.disk.?.drainWriter();
        // The two points' fixed arrays and the history's ids ride beside the model's state.
        const sets = dsv41_prefix.liveOf(&hc).points.items.len;
        try testing.expectEqual(@as(usize, 2), sets);
        try testing.expect(dsv41_prefix.liveOf(&hc).bytes() > all.len * @sizeOf(u32));
        try testing.expect(dsv41_prefix.liveOf(&hc).bytes() <= sets * net.m.cfg.stateFixedBytes(true) + all.len * @sizeOf(u32));

        // The live state serves: the deepest point under the 610 shared tokens, with no stored copy read.
        var target = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
        defer target.deinit();
        var moe: usize = 0;
        const res = try dsv41_prefix.lookupAndRestoreDsv41(&hc, &target, &moe, net.m, s, next, false, 0, null, &.{}, 9, false);
        try testing.expectEqual(@as(usize, prompt_end), res.matched);
        try testing.expectEqual(@as(usize, prompt_end), target.step);
        try testing.expectEqual(@as(usize, prompt_end), moe);
        try testing.expect(hc.last_restored_live);
        try testing.expectEqual(@as(?u64, null), hc.last_restored_disk_id);
        live_point = try dsv41_prefix.capture(testing.allocator, net.m, prompt_end);
        via_live = try dsv41_model.extend(net.m, next[prompt_end..], .all);
        live_end = try dsv41_prefix.capture(testing.allocator, net.m, next.len);
    }
    defer live_point.deinit(testing.allocator);
    defer _ = mlx.mlx_array_free(via_live);
    defer live_end.deinit(testing.allocator);

    // A tier that never saw the write restores the same point from its file.
    var fresh = try dsv41SsdOnlyCache(io, base, "dsv41-live");
    defer fresh.deinit();
    dsv41_model.resetState(net.m);
    var ssd_target = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
    defer ssd_target.deinit();
    var ssd_moe: usize = 0;
    const from_ssd = try dsv41_prefix.lookupAndRestoreDsv41(&fresh, &ssd_target, &ssd_moe, net.m, s, next, false, 0, null, &.{}, 9, false);
    try testing.expectEqual(@as(usize, prompt_end), from_ssd.matched);
    try testing.expect(!fresh.last_restored_live);
    try testing.expect(fresh.last_restored_disk_id != null);
    var ssd_point = try dsv41_prefix.capture(testing.allocator, net.m, prompt_end);
    defer ssd_point.deinit(testing.allocator);
    try expectCheckpointBits(&ssd_point, &live_point);
    const via_ssd = try dsv41_model.extend(net.m, next[prompt_end..], .all);
    defer _ = mlx.mlx_array_free(via_ssd);
    try mlx_ops.expectArrayBits(via_ssd, via_live);
    var ssd_end = try dsv41_prefix.capture(testing.allocator, net.m, next.len);
    defer ssd_end.deinit(testing.allocator);
    try expectCheckpointBits(&ssd_end, &live_end);
}

test "DeepSeek live rollback: another conversation, a replaced state or a point behind a stored one takes the normal path (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    var first_buf: [600]u32 = undefined;
    const first = dsv41LongPrompt(&net, &first_buf, null, 0);
    var hc = try dsv41SsdOnlyCache(io, base, "dsv41-live-miss");
    defer hc.deinit();

    const Turn = struct {
        fn run(h: *pc.HotPrefixCache, n: *Dsv41Net, tokens: []const u32) !void {
            dsv41_model.resetState(n.m);
            var cache = try KVCache.initWithConfig(testing.allocator, n.m.cfg.layers, kv_quant.KVQuantConfig.dense);
            defer cache.deinit();
            var cps: std.ArrayList(SSMCheckpoint) = .empty;
            _ = mlx.mlx_array_free(try dsv41_model.extend(n.m, tokens[0..512], .last));
            try cps.append(testing.allocator, try dsv41_prefix.captureShared(testing.allocator, n.m, 512));
            cache.step = 512;
            dsv41_prefix.writeThroughDsv41(h, n.m, &cache, tokens[0..512], false, .{}, cps.items, .chunk);
            _ = mlx.mlx_array_free(try dsv41_model.extend(n.m, tokens[512..], .last));
            cache.step = tokens.len;
            try dsv41_prefix.markRows(&cache, mlx.gpuStream());
            _ = try h.commitWithState(&cache, tokens, false, 0, try cps.toOwnedSlice(testing.allocator), null);
            _ = try dsv41_prefix.publishLiveDsv41(h, n.m, tokens, false, .{}, kv_quant.KVQuantConfig.dense);
            h.flushPendingDisk(mlx.gpuStream());
            h.disk.?.drainWriter();
        }
    };
    var next_buf: [620]u32 = undefined;
    @memcpy(next_buf[0..580], first[0..580]);
    for (next_buf[580..], 580..) |*t, i| t.* = (net.ids[i % net.ids.len] + 1) % 90;

    // Another conversation shares 100 tokens, short of every point: nothing is restored and the points are dropped.
    try Turn.run(&hc, &net, first);
    var other: [620]u32 = undefined;
    @memcpy(other[0..100], first[0..100]);
    for (other[100..]) |*t| t.* = 92;
    try testing.expectEqual(@as(usize, 0), (try dsv41Lookup(&hc, &net, &other)).matched);
    try testing.expect(!hc.last_restored_live);
    try testing.expectEqual(@as(usize, 0), dsv41_prefix.liveOf(&hc).points.items.len);
    try testing.expectEqual(@as(u64, 0), dsv41_prefix.liveOf(&hc).bytes());

    // The model's state was replaced after the turn: the stored point serves.
    try Turn.run(&hc, &net, first);
    dsv41_model.resetState(net.m);
    const stored = try dsv41Lookup(&hc, &net, &next_buf);
    try testing.expectEqual(@as(usize, 512), stored.matched);
    try testing.expect(!hc.last_restored_live);
    try testing.expect(hc.last_restored_disk_id != null);
    // The restored point is the first of this request's own.
    try testing.expectEqual(@as(usize, 1), dsv41_prefix.liveOf(&hc).points.items.len);
    try testing.expectEqual(@as(usize, 512), dsv41_prefix.liveOf(&hc).points.items[0].pos);

    // The live state serves where it can: the same prompt after a finished turn.
    try Turn.run(&hc, &net, first);
    const again = try dsv41Lookup(&hc, &net, &next_buf);
    try testing.expectEqual(@as(usize, 512), again.matched);
    try testing.expect(hc.last_restored_live);
}

// A cancelled request publishes its live record when the scheduler culls it, before the next exclusive request is
// admitted (`cullDecodingWith`); its tokens are never paired with that request's state, whatever happens to it.
test "DeepSeek live rollback: a follow-up cancelled in its prefill after rolling the record back leaves the last turn's points to its retry and to the next handover (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    const io = std.testing.io;
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    var first_buf: [flush_first_len]u32 = undefined;
    var gen: [40]u32 = undefined;
    const first = flushTurnTokens(&net, &first_buf, &gen);
    var next: [flush_first_len + 40 + 30]u32 = undefined;
    @memcpy(next[0..flush_first_len], first);
    @memcpy(next[flush_first_len..][0..40], &gen);
    for (next[flush_first_len + 40 ..], 0..) |*t, i| t.* = (net.ids[(i * 5 + 2) % net.ids.len] + 9) % 90;
    var other: [300]u32 = undefined;
    for (&other, 0..) |*t, i| t.* = (net.ids[(i * 3 + 1) % net.ids.len] + 11) % 90;
    for ([_]bool{ false, true }) |handover| {
        errdefer std.debug.print("DeepSeek live rollback: {s}\n", .{if (handover) "the handover" else "the retry"});
        var tmp = std.testing.tmpDir(.{ .iterate = true });
        defer tmp.cleanup();
        var buf: [512]u8 = undefined;
        const base = buf[0..try tmp.dir.realPath(io, &buf)];
        var want_end: SSMCheckpoint = undefined;
        var want_thought: SSMCheckpoint = undefined;
        var hc = try dsv41SplitCache(io, base, "dsv41-cancelled-rollback", &net, 128);
        defer hc.deinit();
        try flushTurn(&net, &hc, first, &gen, &want_end, &want_thought);
        defer want_end.deinit(testing.allocator);
        defer want_thought.deinit(testing.allocator);
        // The follow-up rolls the live state back to the thought point, prefills a chunk and is cancelled: no publish.
        const res = try dsv41Lookup(&hc, &net, &next);
        try testing.expectEqual(@as(usize, flush_thought), res.matched);
        try testing.expect(hc.last_restored_live);
        _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, next[flush_thought .. flush_thought + 20], .last));
        if (!handover) {
            const again = try dsv41Lookup(&hc, &net, &next);
            try testing.expectEqual(@as(usize, flush_thought), again.matched);
            try testing.expect(hc.last_restored_live);
            continue;
        }
        _ = try dsv41Lookup(&hc, &net, &other);
        hc.disk.?.drainWriter();
        try testing.expectEqual(@as(u64, 0), hc.disk.?.writeErrors());
        // The follow-up landed on the thought point, so the prompt-end point under it is superseded and not stored.
        try testing.expectEqualSlices(u32, &.{ 512, flush_thought }, hc.disk.?.entries.items[0].ssm_positions);
        try expectPointOnDisk(&hc, &net, &want_thought);
    }
}

test "DeepSeek live rollback: a cancelled request's record, published at the cull, never serves a request that continues it from the next one's state (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    const a = testing.allocator;
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    var a_buf: [60]u32 = undefined;
    const turn_a = dsv41LongPrompt(&net, &a_buf, null, 0);
    var b_buf: [60]u32 = undefined;
    for (&b_buf, 0..) |*t, i| t.* = if (i < 10) turn_a[i] else (net.ids[(i * 3 + 1) % net.ids.len] + 7) % 90;
    var live: dsv41_prefix.Live = .{};
    defer live.deinit(a);

    // A: a prefill point at 20, decodes to 40, is cancelled, and publishes at the cull.
    dsv41_model.resetState(net.m);
    _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, turn_a[0..20], .last));
    {
        var cp = try dsv41_prefix.capture(a, net.m, 20);
        defer cp.deinit(a);
        try live.keep(a, net.m, &cp, null);
    }
    _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, turn_a[20..40], .last));
    try live.publish(a, net.m, turn_a[0..40], false, 0, null);

    // B shares 10 tokens, short of every point: its lookup drops the record, it prefills cold to a point at 30 and
    // is cancelled mid-prefill, which publishes nothing.
    try testing.expectEqual(@as(?usize, null), try live.pick(net.m, &b_buf, false, std.math.maxInt(u32)));
    live.clear(a);
    dsv41_model.resetState(net.m);
    _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, b_buf[0..30], .last));
    {
        var cp = try dsv41_prefix.capture(a, net.m, 30);
        defer cp.deinit(a);
        try live.keep(a, net.m, &cp, null);
    }

    // C continues A's conversation: B's state is no state for it.
    var c_buf: [50]u32 = undefined;
    @memcpy(c_buf[0..40], turn_a[0..40]);
    for (c_buf[40..]) |*t| t.* = 93;
    try testing.expectEqual(@as(?usize, null), try live.pick(net.m, &c_buf, false, std.math.maxInt(u32)));
}

test "DeepSeek SSD tier: the namespace names the layout and another layout's entries are never read; with both tiers the RAM entry serves the active session and, once it is gone, the SSD entry does; under the engine's default KV scheme, which every slot cache carries, a commit restores after a restart (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    const io = std.testing.io;
    const dir = try dsv41_model_test.fixtureDir();
    var cfg = try model_parse.parseConfig(io, testing.allocator, dir);
    defer cfg.deinit(testing.allocator);
    cfg.stream_mtp_head = true;
    const tag = cfg.cacheLayoutNamespace() orelse return error.TestUnexpectedResult;
    try testing.expectEqualStrings(dsv41_prefix.namespaceTag(cfg.drafterOn()), tag);
    // C2: DSpark on/off share canonical trunk namespace ("dsv41-state-v7").
    try testing.expectEqualStrings(dsv41_prefix.namespaceTag(true), dsv41_prefix.namespaceTag(false));
    const a = try disk_placement.modelFingerprintWithLayout(testing.allocator, io, dir, dsv41_prefix.namespaceTag(true));
    defer testing.allocator.free(a);
    const b = try disk_placement.modelFingerprintWithLayout(testing.allocator, io, dir, "dsv41-state-v7-simd");
    defer testing.allocator.free(b);
    try testing.expect(!std.mem.eql(u8, a, b));

    // An entry stored under one fingerprint is a miss under the other.
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    var first_buf: [600]u32 = undefined;
    const first = dsv41LongPrompt(&net, &first_buf, null, 0);
    {
        var hc = try dsv41SsdOnlyCache(io, base, a);
        defer hc.deinit();
        dsv41_model.resetState(net.m);
        var cps: std.ArrayList(SSMCheckpoint) = .empty;
        try net.prefill(first, &.{ 256, 256, 88 }, 0, &.{ 0, 1 }, &cps);
        var cache = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
        defer cache.deinit();
        cache.step = first.len;
        try dsv41_prefix.markRows(&cache, mlx.gpuStream());
        _ = try hc.commitWithState(&cache, first, false, 0, try cps.toOwnedSlice(testing.allocator), null);
        hc.flushPendingDisk(s);
        hc.disk.?.drainWriter();
    }
    var next_buf: [620]u32 = undefined;
    @memcpy(next_buf[0..600], first);
    for (next_buf[600..]) |*t| t.* = 91;
    // Entries written by the SIMD attention kernel (the tag before the matrix-unit arm) are never restored.
    const old = try disk_placement.modelFingerprintWithLayout(testing.allocator, io, dir, "dsv41-state-v2-dspark");
    defer testing.allocator.free(old);
    try testing.expect(!std.mem.eql(u8, old, a));
    var tmp_old = std.testing.tmpDir(.{ .iterate = true });
    defer tmp_old.cleanup();
    var buf_old: [512]u8 = undefined;
    const base_old = buf_old[0..try tmp_old.dir.realPath(io, &buf_old)];
    {
        var hc = try dsv41SsdOnlyCache(io, base_old, old);
        defer hc.deinit();
        dsv41_model.resetState(net.m);
        var cps: std.ArrayList(SSMCheckpoint) = .empty;
        try net.prefill(first, &.{ 256, 256, 88 }, 0, &.{ 0, 1 }, &cps);
        var cache = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
        defer cache.deinit();
        cache.step = first.len;
        try dsv41_prefix.markRows(&cache, mlx.gpuStream());
        _ = try hc.commitWithState(&cache, first, false, 0, try cps.toOwnedSlice(testing.allocator), null);
        hc.flushPendingDisk(s);
        hc.disk.?.drainWriter();
    }
    for ([_]struct { fp: []const u8, want: usize }{ .{ .fp = old, .want = 512 }, .{ .fp = a, .want = 0 } }) |arm| {
        var hc = try dsv41SsdOnlyCache(io, base_old, arm.fp);
        defer hc.deinit();
        dsv41_model.resetState(net.m);
        var target = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
        defer target.deinit();
        var moe: usize = 0;
        const res = try dsv41_prefix.lookupAndRestoreDsv41(&hc, &target, &moe, net.m, s, &next_buf, false, 0, null, &.{}, 9, false);
        try testing.expectEqual(arm.want, res.matched);
    }
    for ([_]struct { fp: []const u8, want: usize }{ .{ .fp = a, .want = 512 }, .{ .fp = b, .want = 0 } }) |arm| {
        var hc = try dsv41SsdOnlyCache(io, base, arm.fp);
        defer hc.deinit();
        dsv41_model.resetState(net.m);
        var target = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
        defer target.deinit();
        var moe: usize = 0;
        const res = try dsv41_prefix.lookupAndRestoreDsv41(&hc, &target, &moe, net.m, s, &next_buf, false, 0, null, &.{}, 9, false);
        try testing.expectEqual(arm.want, res.matched);
    }

    // Both tiers: the RAM entry serves first, the SSD entry once it is gone.
    {
        var tmp_both = std.testing.tmpDir(.{ .iterate = true });
        defer tmp_both.cleanup();
        var buf_both: [512]u8 = undefined;
        const base_both = buf_both[0..try tmp_both.dir.realPath(io, &buf_both)];
        var hc = pc.HotPrefixCache.initWithMem(testing.allocator, 4, 0);
        defer hc.deinit();
        hc.hybrid = true;
        hc.disk = try kv_disk_cache.DiskTier.init(testing.allocator, io, base_both, "dsv41-both", 0, 128);
        hc.disk.?.enableBackgroundWriter();
        dsv41_model.resetState(net.m);
        var cps: std.ArrayList(SSMCheckpoint) = .empty;
        try net.prefill(first, &.{ 256, 256, 88 }, 0, &.{ 0, 1 }, &cps);
        var cache = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
        defer cache.deinit();
        cache.step = first.len;
        try dsv41_prefix.markRows(&cache, mlx.gpuStream());
        try testing.expectEqual(pc.CommitStatus{ .ok = first.len }, try hc.commitWithState(&cache, first, false, 0, try cps.toOwnedSlice(testing.allocator), null));
        hc.flushPendingDisk(s);
        hc.disk.?.drainWriter();
        try testing.expectEqual(@as(u64, 0), hc.disk.?.writeErrors());
        try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());

        const ram = try dsv41Lookup(&hc, &net, &next_buf);
        try testing.expectEqual(@as(usize, 512), ram.matched);
        try testing.expect(hc.last_restored_disk_id == null);
        // Dropping the RAM entry leaves the disk copy, which restores the same point.
        hc.evictAt(0, "test");
        try testing.expectEqual(@as(u64, 0), hc.residentBytes());
        const disk = try dsv41Lookup(&hc, &net, &next_buf);
        try testing.expectEqual(@as(usize, 512), disk.matched);
        try testing.expect(hc.last_restored_disk_id != null);
    }

    // The engine's default KV scheme, which every slot cache carries: commit, restart, restore.
    {
        var tmp_kv = std.testing.tmpDir(.{ .iterate = true });
        defer tmp_kv.cleanup();
        var buf_kv: [512]u8 = undefined;
        const base_kv = buf_kv[0..try tmp_kv.dir.realPath(io, &buf_kv)];
        const kv = kv_quant.KVQuantConfig.engine_default;
        try testing.expect(kv.scheme != .off);
        {
            var hc = try dsv41SsdOnlyCache(io, base_kv, "dsv41-kv8");
            defer hc.deinit();
            dsv41_model.resetState(net.m);
            var cps: std.ArrayList(SSMCheckpoint) = .empty;
            try net.prefill(first, &.{ 256, 256, 88 }, 0, &.{ 0, 1 }, &cps);
            var cache = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv);
            defer cache.deinit();
            cache.step = first.len;
            try dsv41_prefix.markRows(&cache, mlx.gpuStream());
            try testing.expectEqual(pc.CommitStatus{ .disk_only = first.len }, try hc.commitWithState(&cache, first, false, 0, try cps.toOwnedSlice(testing.allocator), null));
            hc.flushPendingDisk(s);
            hc.disk.?.drainWriter();
            try testing.expectEqual(@as(u64, 0), hc.disk.?.writeErrors());
            try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
        }
        var hc = try dsv41SsdOnlyCache(io, base_kv, "dsv41-kv8");
        defer hc.deinit();
        dsv41_model.resetState(net.m);
        var target = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv);
        defer target.deinit();
        var moe: usize = 0;
        const res = try dsv41_prefix.lookupAndRestoreDsv41(&hc, &target, &moe, net.m, s, &next_buf, false, 0, null, &.{}, 9, false);
        try testing.expectEqual(@as(usize, 512), res.matched);
        try testing.expectEqual(@as(usize, 512), (try dsv41_model.ensureState(net.m)).n);
    }
}

test "DeepSeek SSD tier: an image's restore points never land in, or come from, another same-size image's record (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    // Images A and B have one size, so their prompts carry the same ids; A's rows are stood in for by the state of
    // another prompt, which is what other pixels at the image rows give.
    try mlx.requireGpu();
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    var b_buf: [700]u32 = undefined;
    const ids = dsv41LongPrompt(&net, &b_buf, null, 0);
    var a_buf: [700]u32 = undefined;
    for (&a_buf, 0..) |*t, i| t.* = if (i < 100) ids[i] else (ids[i] + 1) % 90;
    const ka: u64 = 0xA1A1_A1A1_A1A1_A1A1;
    const kb: u64 = 0xB2B2_B2B2_B2B2_B2B2;
    const image_at: u32 = 100;

    var hc = try dsv41SplitCache(io, base, "dsv41-media-swap", &net, 128);
    defer hc.deinit();
    var cache = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
    defer cache.deinit();

    // Image A: its prefill writes the point at 512 through, then the client disconnects.
    dsv41_model.resetState(net.m);
    _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, a_buf[0..512], .last));
    {
        var cps = [1]SSMCheckpoint{try dsv41_prefix.captureShared(testing.allocator, net.m, 512)};
        defer cps[0].deinit(testing.allocator);
        cache.step = 512;
        dsv41_prefix.writeThroughDsv41(&hc, net.m, &cache, ids[0..512], false, .{ .key = ka, .start = image_at }, &cps, .chunk);
    }

    // Image B: a cold prefill (A's record holds other pixels), writing its points through at 512 and 640.
    dsv41_model.resetState(net.m);
    _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, ids[0..512], .last));
    var b_512 = try dsv41_prefix.capture(testing.allocator, net.m, 512);
    defer b_512.deinit(testing.allocator);
    {
        var cps = [1]SSMCheckpoint{try dsv41_prefix.captureShared(testing.allocator, net.m, 512)};
        defer cps[0].deinit(testing.allocator);
        cache.step = 512;
        dsv41_prefix.writeThroughDsv41(&hc, net.m, &cache, ids[0..512], false, .{ .key = kb, .start = image_at }, &cps, .chunk);
    }
    _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, ids[512..640], .last));
    var b_640 = try dsv41_prefix.capture(testing.allocator, net.m, 640);
    defer b_640.deinit(testing.allocator);
    {
        var cps = [1]SSMCheckpoint{try dsv41_prefix.captureShared(testing.allocator, net.m, 640)};
        defer cps[0].deinit(testing.allocator);
        cache.step = 640;
        dsv41_prefix.writeThroughDsv41(&hc, net.m, &cache, ids[0..640], false, .{ .key = kb, .start = image_at }, &cps, .chunk);
    }
    hc.disk.?.drainWriter();

    // Image B's next requests restore B's own points, bit for bit.
    for ([_]usize{ 600, 700 }, [_]*const SSMCheckpoint{ &b_512, &b_640 }) |len, want| {
        dsv41_model.resetState(net.m);
        var target = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
        defer target.deinit();
        var moe: usize = 0;
        const res = try dsv41_prefix.lookupAndRestoreDsv41(&hc, &target, &moe, net.m, s, ids[0..len], false, kb, image_at, &.{}, null, false);
        try testing.expectEqual(want.pos, res.matched);
        var got = try dsv41_prefix.capture(testing.allocator, net.m, res.matched);
        defer got.deinit(testing.allocator);
        try expectCheckpointBits(want, &got);
    }
}

test "DeepSeek joined rows: a lookup with no state lent refuses before it touches a state or the live record (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    const a = testing.allocator;
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    var hc = pc.HotPrefixCache.init(a, 4);
    defer hc.deinit();
    var turn_buf: [40]u32 = undefined;
    const turn = dsv41LongPrompt(&net, &turn_buf, null, 0);
    // A one-row load's finished request: its state parked at the turn's end, its record published.
    dsv41_model.resetState(net.m);
    _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, turn[0..20], .last));
    {
        var cp = try dsv41_prefix.capture(a, net.m, 20);
        defer cp.deinit(a);
        try dsv41_prefix.liveOf(&hc).keep(a, net.m, &cp, null);
    }
    _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, turn[20..], .last));
    try dsv41_prefix.liveOf(&hc).publish(a, net.m, turn, false, 0, null);

    // The load joins rows; a restore whose slot lent no request is refused, whether it would restore or reset.
    net.m.serves_rows = true;
    for ([_]bool{ true, false }) |skip| {
        var target = try KVCache.initWithConfig(a, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
        defer target.deinit();
        var off: usize = 0;
        try expectError(error.Dsv41StateNotLent, dsv41_prefix.lookupAndRestoreDsv41(&hc, &target, &off, net.m, mlx.gpuStream(), turn[0..30], false, 0, null, &.{}, null, skip));
        try testing.expectEqual(@as(usize, 0), target.step);
    }
    net.m.serves_rows = false;
    // Nothing was touched: the state still stands at the turn's end and the record still serves it.
    try testing.expect(dsv41_prefix.liveOf(&hc).ready);
    try testing.expectEqual(turn.len, (try dsv41_model.ensureState(net.m)).n);
    try testing.expectEqual(@as(?usize, 0), try dsv41_prefix.liveOf(&hc).pick(net.m, turn[0..30], false, std.math.maxInt(u32)));
}

test "DeepSeek joined rows: each request's points reach the SSD tier and none stays live; its next turn restores there behind the reply, beside another request (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    const io = std.testing.io;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const base = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    var hc = try dsv41SsdOnlyCache(io, base, "dsv41-rows");
    defer hc.deinit();
    net.m.serves_rows = true;
    defer net.m.serves_rows = false;

    const len = 600;
    var a_buf: [len]u32 = undefined;
    const turn_a = dsv41LongPrompt(&net, &a_buf, null, 0);
    var b_buf: [len]u32 = undefined;
    for (&b_buf, 0..) |*t, i| t.* = (net.ids[(i * 3 + 1) % net.ids.len] + 2) % 90;
    const turn_b: []const u32 = &b_buf;
    var reply: [12]u32 = undefined;
    for (&reply, 0..) |*t, i| t.* = (net.ids[(i * 7 + 1) % net.ids.len] + 3) % 90;
    const point = len + reply.len;
    var tokens_a: [point]u32 = undefined;
    @memcpy(tokens_a[0..len], turn_a);
    @memcpy(tokens_a[len..], &reply);

    var ra: dsv41_model.Request = .{};
    defer ra.deinit();
    var rb: dsv41_model.Request = .{};
    defer rb.deinit();
    var cache_a = try KVCache.initWithConfig(a, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
    defer cache_a.deinit();
    var cache_b = try KVCache.initWithConfig(a, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
    defer cache_b.deinit();
    var cps_a: std.ArrayList(SSMCheckpoint) = .empty;
    defer {
        for (cps_a.items) |*cp| cp.deinit(a);
        cps_a.deinit(a);
    }
    var cps_b: std.ArrayList(SSMCheckpoint) = .empty;
    defer {
        for (cps_b.items) |*cp| cp.deinit(a);
        cps_b.deinit(a);
    }
    const reqs = [2]*dsv41_model.Request{ &ra, &rb };
    const caches = [2]*KVCache{ &cache_a, &cache_b };
    const cpss = [2]*std.ArrayList(SSMCheckpoint){ &cps_a, &cps_b };
    const turns = [2][]const u32{ turn_a, turn_b };

    // Both prefill to 512, A first, each writing its point through over its own state; then both finish their prompts.
    var want_512: [2]SSMCheckpoint = undefined;
    for (0..2) |i| {
        const l = dsv41_model.lend(net.m, reqs[i]);
        defer l.end();
        _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, turns[i][0..512], .last));
        want_512[i] = try dsv41_prefix.capture(a, net.m, 512);
        try cpss[i].append(a, try dsv41_prefix.captureShared(a, net.m, 512));
        caches[i].step = 512;
        dsv41_prefix.writeThroughDsv41(&hc, net.m, caches[i], turns[i][0..512], false, .{}, cpss[i].items, .chunk);
        try testing.expect(cpss[i].items[0].isReleased());
        try testing.expectEqual(@as(usize, 0), dsv41_prefix.liveOf(&hc).points.items.len);
    }
    defer for (&want_512) |*w| w.deinit(a);
    for (0..2) |i| {
        const l = dsv41_model.lend(net.m, reqs[i]);
        defer l.end();
        _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, turns[i][512..], .last));
        caches[i].step = len;
    }
    // A replies a token at a time, B decoding between its steps; A's state behind the reply goes to the tier.
    for (reply) |t| {
        for (0..2) |i| {
            const l = dsv41_model.lend(net.m, reqs[i]);
            defer l.end();
            _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, if (i == 0) &.{t} else &.{(t + 5) % 90}, .last));
        }
    }
    const b_at = (rb.state orelse return error.TestUnexpectedResult).n;
    var want_point: SSMCheckpoint = undefined;
    {
        const l = dsv41_model.lend(net.m, &ra);
        defer l.end();
        want_point = try dsv41_prefix.capture(a, net.m, point);
        cache_a.step = point;
        try dsv41_prefix.writeDecodePointDsv41(&hc, &cache_a, net.m, &tokens_a, false, .{});
    }
    defer want_point.deinit(a);
    try testing.expectEqual(@as(usize, 0), dsv41_prefix.liveOf(&hc).points.items.len);
    try testing.expect(!dsv41_prefix.liveOf(&hc).ready);

    // Each request's end commits its own rows over the points it handed the tier.
    try dsv41_prefix.markRows(&cache_a, s);
    try testing.expectEqual(pc.CommitStatus{ .disk_only = point }, try hc.commitWithState(&cache_a, &tokens_a, false, 0, try cps_a.toOwnedSlice(a), null));
    cache_b.step = len;
    try dsv41_prefix.markRows(&cache_b, s);
    try testing.expectEqual(pc.CommitStatus{ .disk_only = len }, try hc.commitWithState(&cache_b, turn_b, false, 0, try cps_b.toOwnedSlice(a), null));
    hc.flushPendingDisk(s);
    hc.disk.?.drainWriter();
    try testing.expectEqual(@as(u64, 0), hc.disk.?.writeErrors());
    try testing.expectEqual(@as(usize, 2), hc.disk.?.entryCount());

    // A's next turn repeats the reply and restores right behind it; a prompt that leaves A's turn early, and B's own next
    // turn, restore at their prefill points. Each restore goes into a new request; B's running state is not touched.
    var next_buf: [point + 40]u32 = undefined;
    @memcpy(next_buf[0..point], &tokens_a);
    for (next_buf[point..], point..) |*t, i| t.* = (net.ids[i % net.ids.len] + 1) % 90;
    var early_buf: [len]u32 = undefined;
    for (&early_buf, 0..) |*t, i| t.* = if (i < 560) turn_a[i] else (net.ids[i % net.ids.len] + 4) % 90;
    var b_next_buf: [len + 30]u32 = undefined;
    for (&b_next_buf, 0..) |*t, i| t.* = if (i < 540) turn_b[i] else (net.ids[i % net.ids.len] + 6) % 90;
    const cases = [_]struct { prompt: []const u32, at: usize, want: *const SSMCheckpoint }{
        .{ .prompt = &next_buf, .at = point, .want = &want_point },
        .{ .prompt = &early_buf, .at = 512, .want = &want_512[0] },
        .{ .prompt = &b_next_buf, .at = 512, .want = &want_512[1] },
    };
    for (cases) |c| {
        var rc: dsv41_model.Request = .{};
        defer rc.deinit();
        const l = dsv41_model.lend(net.m, &rc);
        defer l.end();
        var target = try KVCache.initWithConfig(a, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
        defer target.deinit();
        var moe: usize = 0;
        const res = try dsv41_prefix.lookupAndRestoreDsv41(&hc, &target, &moe, net.m, s, c.prompt, false, 0, null, &.{}, 9, false);
        try testing.expectEqual(c.at, res.matched);
        try testing.expect(hc.last_restored_disk_id != null);
        var got = try dsv41_prefix.capture(a, net.m, c.at);
        defer got.deinit(a);
        try expectCheckpointBits(c.want, &got);
        try testing.expectEqual(b_at, rb.state.?.n);
        try testing.expectEqual(@as(usize, 0), dsv41_prefix.liveOf(&hc).points.items.len);
    }
}

/// One conversation's turn as a slot runs it: seated before its lookup, prefilled over a written-through point at each
/// of `cuts`, decoded, published with a point behind the reply. The caller's `reset` parks it. The state behind the reply.
const SeatTurn = struct {
    fn run(net: *Dsv41Net, hc: *pc.HotPrefixCache, r: *dsv41_model.Request, prompt: []const u32, cuts: []const usize, reply: []const u32, tokens: []u32) !SSMCheckpoint {
        const al = testing.allocator;
        dsv41_prefix.seatRequest(hc, net.m, r, prompt, false, .{}, 0);
        var cache = try KVCache.initWithConfig(al, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
        defer cache.deinit();
        const l = dsv41_model.lend(net.m, r);
        defer l.end();
        var moe: usize = 0;
        const res = try dsv41_prefix.lookupAndRestoreDsv41(hc, &cache, &moe, net.m, mlx.gpuStream(), prompt, false, 0, null, &.{}, 9, false);
        try testing.expectEqual(@as(usize, 0), res.matched);
        var at: usize = 0;
        for (cuts) |cut| {
            _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, prompt[at..cut], .last));
            var cps = [1]SSMCheckpoint{try dsv41_prefix.captureShared(al, net.m, cut)};
            defer cps[0].deinit(al);
            cache.step = cut;
            dsv41_prefix.writeThroughDsv41(hc, net.m, &cache, prompt[0..cut], false, .{}, &cps, .chunk);
            at = cut;
        }
        _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, prompt[at..], .last));
        for (reply) |t| _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, &.{t}, .last));
        @memcpy(tokens[0..prompt.len], prompt);
        @memcpy(tokens[prompt.len..], reply);
        const want = try dsv41_prefix.capture(al, net.m, tokens.len);
        try testing.expect(try dsv41_prefix.keepEndPointDsv41(hc, net.m, tokens.len, null));
        _ = try dsv41_prefix.publishLiveDsv41(hc, net.m, tokens, false, .{}, cache.config);
        return want;
    }
};

test "DeepSeek seats: a joined request parks its state and record on its seat, its next turn rolls the state back behind the reply with no read beside another conversation, and a third conversation takes the least recently used seat once its points are on SSD (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    const io = std.testing.io;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const base = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    var hc = try dsv41SsdOnlyCache(io, base, "dsv41-seats");
    defer hc.deinit();
    net.m.serves_rows = true;
    defer net.m.serves_rows = false;
    try dsv41_model.setSeats(net.m, 2);

    const len = 600;
    var a_buf: [len]u32 = undefined;
    const turn_a = dsv41LongPrompt(&net, &a_buf, null, 0);
    var b_buf: [len]u32 = undefined;
    for (&b_buf, 0..) |*t, i| t.* = (net.ids[(i * 3 + 1) % net.ids.len] + 2) % 90;
    var c_buf: [len]u32 = undefined;
    for (&c_buf, 0..) |*t, i| t.* = (net.ids[(i * 5 + 2) % net.ids.len] + 7) % 90;
    const turns = [3][]const u32{ turn_a, &b_buf, &c_buf };
    var reply: [12]u32 = undefined;
    for (&reply, 0..) |*t, i| t.* = (net.ids[(i * 7 + 1) % net.ids.len] + 3) % 90;
    const point = len + reply.len;

    var reqs: [3]dsv41_model.Request = @splat(.{});
    defer for (&reqs) |*r| r.deinit();
    var tokens: [3][point]u32 = undefined;
    var wants: [2]SSMCheckpoint = undefined;
    for (0..2) |i| {
        wants[i] = try SeatTurn.run(&net, &hc, &reqs[i], turns[i], &.{512}, &reply, &tokens[i]);
        // While it runs it holds a seat of its own; nothing is parked there.
        try testing.expectEqual(@as(?u8, @intCast(i)), reqs[i].seat);
        try testing.expect(net.m.seats[i].req.state == null);
    }
    defer for (&wants) |*w| w.deinit(a);
    hc.disk.?.drainWriter();
    const written = hc.disk.?.point_bytes_written;
    // Each request's end parks its state on its seat: the request holds none, and the model's parked bytes are the two.
    try testing.expectEqual(@as(u64, 0), dsv41_prefix.seatsBytes(&hc, net.m));
    for (reqs[0..2]) |*r| r.reset();
    for (reqs[0..2], net.m.seats) |*r, *seat| {
        try testing.expect(r.state == null and r.seat == null);
        try testing.expectEqual(point, seat.req.state.?.n);
        try testing.expect(seat.holder == null);
    }
    const parked = dsv41_prefix.seatsBytes(&hc, net.m);
    try testing.expect(parked >= 2 * point * @sizeOf(u32));

    // A's next turn repeats its reply: it takes A's seat, though B's was parked last, and the state rolls back behind
    // the reply where it stands. Nothing is read and nothing is written, and B's seat is not touched.
    var next_buf: [point + 40]u32 = undefined;
    @memcpy(next_buf[0..point], &tokens[0]);
    for (next_buf[point..], point..) |*t, i| t.* = (net.ids[i % net.ids.len] + 1) % 90;
    var rn: dsv41_model.Request = .{};
    defer rn.deinit();
    dsv41_prefix.seatRequest(&hc, net.m, &rn, &next_buf, false, .{}, 0);
    try testing.expectEqual(@as(?u8, 0), rn.seat);
    {
        const l = dsv41_model.lend(net.m, &rn);
        defer l.end();
        var target = try KVCache.initWithConfig(a, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
        defer target.deinit();
        var moe: usize = 0;
        const res = try dsv41_prefix.lookupAndRestoreDsv41(&hc, &target, &moe, net.m, s, &next_buf, false, 0, null, &.{}, 9, false);
        try testing.expectEqual(@as(usize, point), res.matched);
        try testing.expect(hc.last_restored_live and hc.last_restored_disk_id == null);
        var got = try dsv41_prefix.capture(a, net.m, point);
        defer got.deinit(a);
        try expectCheckpointBits(&wants[0], &got);
    }
    hc.disk.?.drainWriter();
    try testing.expectEqual(written, hc.disk.?.point_bytes_written);
    try testing.expectEqual(point, net.m.seats[1].req.state.?.n);
    // The seat it holds is its own: only B's is parked.
    try testing.expect(dsv41_prefix.seatsBytes(&hc, net.m) < parked);
    rn.reset();

    // A third conversation finds both seats parked: it takes the least recently used (B's), whose record's points reach
    // the tier before the state starts over, so B's next turn restores them from SSD.
    wants[1].deinit(a);
    wants[1] = try SeatTurn.run(&net, &hc, &reqs[2], turns[2], &.{512}, &reply, &tokens[2]);
    try testing.expectEqual(@as(?u8, 1), reqs[2].seat);
    hc.disk.?.drainWriter();
    try testing.expect(hc.disk.?.point_bytes_written > written);
    reqs[2].reset();
    var b_next: [point + 8]u32 = undefined;
    @memcpy(b_next[0..point], &tokens[1]);
    for (b_next[point..], point..) |*t, i| t.* = (net.ids[i % net.ids.len] + 6) % 90;
    var rb: dsv41_model.Request = .{};
    defer rb.deinit();
    dsv41_prefix.seatRequest(&hc, net.m, &rb, &b_next, false, .{}, 0);
    // Neither seat is B's now: the one used longest ago is A's.
    try testing.expectEqual(@as(?u8, 0), rb.seat);
    {
        const l = dsv41_model.lend(net.m, &rb);
        defer l.end();
        var target = try KVCache.initWithConfig(a, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
        defer target.deinit();
        var moe: usize = 0;
        const res = try dsv41_prefix.lookupAndRestoreDsv41(&hc, &target, &moe, net.m, s, &b_next, false, 0, null, &.{}, 9, false);
        try testing.expectEqual(@as(usize, point), res.matched);
        try testing.expect(!hc.last_restored_live and hc.last_restored_disk_id != null);
    }

    // With every seat held a request runs with none, as a joined request did before seats: no record, and its state
    // goes with it.
    var rx: dsv41_model.Request = .{};
    defer rx.deinit();
    dsv41_prefix.seatRequest(&hc, net.m, &reqs[2], turns[2], false, .{}, 0);
    try testing.expect(reqs[2].seat != null);
    dsv41_prefix.seatRequest(&hc, net.m, &rx, turns[0], false, .{}, 0);
    try testing.expectEqual(@as(?u8, null), rx.seat);
    {
        const l = dsv41_model.lend(net.m, &rx);
        defer l.end();
        try testing.expect(dsv41_prefix.liveFor(&hc, net.m) == null);
    }

    // Admission's release: C's seat parks first, so it is the least recently used, and a prompt that continues C
    // waits. One byte asked: the other seat goes and C's stays. Asked for everything, C's goes too.
    reqs[2].reset();
    rb.reset();
    var c_next: [point + 8]u32 = undefined;
    @memcpy(c_next[0..point], &tokens[2]);
    for (c_next[point..], point..) |*t, i| t.* = (net.ids[i % net.ids.len] + 4) % 90;
    const both = dsv41_prefix.seatsBytes(&hc, net.m);
    const one = dsv41_prefix.releaseSeats(&hc, net.m, 1, &c_next, false, .{});
    try testing.expect(one > 0 and one < both);
    try testing.expect(net.m.seats[0].req.state == null and net.m.seats[1].req.state != null);
    try testing.expectEqual(both - one, dsv41_prefix.seatsBytes(&hc, net.m));
    try testing.expectEqual(both - one, dsv41_prefix.releaseSeats(&hc, net.m, std.math.maxInt(u64), &c_next, false, .{}));
    try testing.expectEqual(@as(u64, 0), dsv41_prefix.seatsBytes(&hc, net.m));
    try testing.expectEqual(@as(u64, 0), dsv41_prefix.releaseSeats(&hc, net.m, 1, &c_next, false, .{}));
}

test "DeepSeek seats: a conversation that only shares a prefix with a parked one takes an empty seat and leaves that one its state and record; the parked one's own next turn takes its seat (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    const io = std.testing.io;
    const a = testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const base = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    var hc = try dsv41SsdOnlyCache(io, base, "dsv41-seat-fork");
    defer hc.deinit();
    net.m.serves_rows = true;
    defer net.m.serves_rows = false;
    try dsv41_model.setSeats(net.m, 2);

    // A's prompt leaves points at 512 and 1024, the deepest one short of its end.
    const len = 1100;
    var a_buf: [len]u32 = undefined;
    for (&a_buf, 0..) |*t, i| t.* = (net.ids[(i * 3 + 1) % net.ids.len] + 2) % 90;
    var reply: [12]u32 = undefined;
    for (&reply, 0..) |*t, i| t.* = (net.ids[(i * 7 + 1) % net.ids.len] + 3) % 90;
    var tokens: [len + reply.len]u32 = undefined;
    var ra: dsv41_model.Request = .{};
    defer ra.deinit();
    var want = try SeatTurn.run(&net, &hc, &ra, &a_buf, &.{ 512, 1024 }, &reply, &tokens);
    defer want.deinit(a);
    ra.reset();
    const rec = &dsv41_prefix.lives(&hc).recs[0];
    try testing.expectEqual(@as(?usize, 1024), rec.pointBelow(len));

    // Another conversation under the same first 600 tokens: A's state could serve it to 512, and it is not A's.
    var b_buf: [len]u32 = undefined;
    @memcpy(b_buf[0..600], a_buf[0..600]);
    for (b_buf[600..], 600..) |*t, i| t.* = (net.ids[(i * 5 + 2) % net.ids.len] + 7) % 90;
    var rb: dsv41_model.Request = .{};
    defer rb.deinit();
    dsv41_prefix.seatRequest(&hc, net.m, &rb, &b_buf, false, .{}, 0);
    try testing.expectEqual(@as(?u8, 1), rb.seat);
    try testing.expectEqual(tokens.len, net.m.seats[0].req.state.?.n);
    try testing.expectEqual(tokens.len, rec.tokens.len);

    // A again, its last message edited past its prompt's last point: its own seat, rolled back there.
    var edit: [len]u32 = a_buf;
    for (edit[1060..], 1060..) |*t, i| t.* = (net.ids[i % net.ids.len] + 11) % 90;
    var re: dsv41_model.Request = .{};
    defer re.deinit();
    dsv41_prefix.seatRequest(&hc, net.m, &re, &edit, false, .{}, 0);
    try testing.expectEqual(@as(?u8, 0), re.seat);
}

test "DeepSeek joined rows: a request that restored from a stored entry links that entry's row segments as it writes through, as at one row (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    const io = std.testing.io;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    var first_buf: [700]u32 = undefined;
    const first = dsv41LongPrompt(&net, &first_buf, null, 0);
    // The next turn repeats 400 tokens and goes its own way: the spans to 384 are the donor's rows.
    var next_buf: [760]u32 = undefined;
    for (&next_buf, 0..) |*t, i| t.* = if (i < 400) first[i] else (net.ids[i % net.ids.len] + 1) % 90;
    const next: []const u32 = &next_buf;
    var hc = try dsv41SplitCache(io, base, "dsv41-rows-heir", &net, 128);
    defer hc.deinit();
    net.m.serves_rows = true;
    defer net.m.serves_rows = false;

    // The donor request prefills with a point at each span and commits.
    var donor: dsv41_model.Request = .{};
    defer donor.deinit();
    {
        const l = dsv41_model.lend(net.m, &donor);
        defer l.end();
        var cps: std.ArrayList(SSMCheckpoint) = .empty;
        try net.prefill(first, &.{ 128, 128, 128, 128, 188 }, 0, &.{ 0, 1, 2, 3, 4 }, &cps);
        var cache = try KVCache.initWithConfig(a, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
        defer cache.deinit();
        cache.step = first.len;
        try dsv41_prefix.markRows(&cache, s);
        _ = try hc.commitWithState(&cache, first, false, 0, try cps.toOwnedSlice(a), null);
        hc.flushPendingDisk(s);
        hc.disk.?.drainWriter();
    }
    try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());

    // The heir, a new request, restores the donor's point at 384 and writes the points behind it through.
    var heir_req: dsv41_model.Request = .{};
    defer heir_req.deinit();
    const l = dsv41_model.lend(net.m, &heir_req);
    defer l.end();
    var target = try KVCache.initWithConfig(a, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
    defer target.deinit();
    var moe: usize = 0;
    const res = try dsv41_prefix.lookupAndRestoreDsv41(&hc, &target, &moe, net.m, s, next, false, 0, null, &.{}, 9, false);
    try testing.expectEqual(@as(usize, 384), res.matched);
    try testing.expectEqual(@as(usize, 384), heir_req.rows_base);
    var cache = try KVCache.initWithConfig(a, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
    defer cache.deinit();
    var at: usize = 384;
    for ([_]usize{ 128, 128 }) |n| {
        _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, next[at .. at + n], .last));
        at += n;
        var one = [1]SSMCheckpoint{try dsv41_prefix.captureShared(a, net.m, at)};
        defer one[0].deinit(a);
        cache.step = at;
        dsv41_prefix.writeThroughDsv41(&hc, net.m, &cache, next[0..at], false, .{}, &one, .chunk);
    }
    hc.disk.?.drainWriter();
    try testing.expectEqual(@as(u64, 0), hc.disk.?.writeErrors());
    try testing.expectEqual(@as(usize, 2), hc.disk.?.entryCount());
    const heir = &hc.disk.?.entries.items[1];
    try testing.expectEqualSlices(u32, &.{ 512, 640 }, heir.ssm_positions);
    try testing.expectEqual(@as(u32, 3), heir.inherited_grown);
    try testing.expectEqual(@as(usize, 5), heir.grown.len);
    try testing.expectEqual(@as(usize, 0), dsv41_prefix.liveOf(&hc).points.items.len);
}

test "DeepSeek SSD tier: restoring from SSD reports disk_restore so a follow-up turn adding a second image inherits row segments past the first image (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    const a = testing.allocator;
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    var tokens_buf: [800]u32 = undefined;
    const tokens = dsv41LongPrompt(&net, &tokens_buf, null, 0);
    const k1: u64 = 0x1111_2222_3333_4444;
    const k2: u64 = 0x5555_6666_7777_8888;
    const img1_at: u32 = 40;
    const img2_at: u32 = 540;
    const chain = [_]pc.MediaSpan{
        .{ .start = img1_at, .key = k1 },
        .{ .start = img2_at, .key = k2 },
    };

    var hc = try dsv41SplitCache(io, base, "dsv41-multi-image-segs", &net, 128);
    defer hc.deinit();
    net.m.serves_rows = true;
    defer net.m.serves_rows = false;

    // Turn 1: image 1 at token 40, persisted through 512 (4 segments: 128, 256, 384, 512).
    var req1: dsv41_model.Request = .{};
    defer req1.deinit();
    var donor_id: u64 = 0;
    {
        const l = dsv41_model.lend(net.m, &req1);
        defer l.end();
        var cps: std.ArrayList(SSMCheckpoint) = .empty;
        try net.prefill(tokens[0..512], &.{ 128, 128, 128, 128 }, 0, &.{ 0, 1, 2, 3 }, &cps);
        defer {
            for (cps.items) |*cp| cp.deinit(a);
            cps.deinit(a);
        }
        var cache = try KVCache.initWithConfig(a, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
        defer cache.deinit();
        cache.step = 512;
        dsv41_prefix.writeThroughDsv41WithMeta(&hc, net.m, &cache, tokens[0..512], false, .{ .key = k1, .start = img1_at }, .{ .media_chain = chain[0..1] }, cps.items, .chunk);
        hc.disk.?.drainWriter();
        try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
        donor_id = hc.disk.?.entries.items[0].id;
    }

    // Turn 2: same prefix + image 2 at token 540; lookup restores 512, reports disk_restore, and write-through
    // inherits all 4 row segments past image 1 by hard link instead of rewriting them.
    var req2: dsv41_model.Request = .{};
    defer req2.deinit();
    const l = dsv41_model.lend(net.m, &req2);
    defer l.end();
    var target = try KVCache.initWithConfig(a, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
    defer target.deinit();
    var moe: usize = 0;
    const res = try dsv41_prefix.lookupAndRestoreDsv41(&hc, &target, &moe, net.m, s, tokens, false, k2, img1_at, &chain, 9, false);
    try testing.expectEqual(@as(usize, 512), res.matched);
    const dr = res.disk_restore orelse return error.TestExpectedDiskRestore;
    try testing.expectEqual(donor_id, dr.id);
    try testing.expectEqual(@as(u32, 512), dr.rows);

    _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, tokens[512..640], .last));
    var cp640 = [1]SSMCheckpoint{try dsv41_prefix.captureShared(a, net.m, 640)};
    defer cp640[0].deinit(a);
    var cache2 = try KVCache.initWithConfig(a, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
    defer cache2.deinit();
    cache2.step = 640;
    dsv41_prefix.writeThroughDsv41WithMeta(&hc, net.m, &cache2, tokens[0..640], false, .{ .key = k2, .start = img1_at }, .{ .restored = dr, .media_chain = &chain }, &cp640, .chunk);
    hc.disk.?.drainWriter();
    try testing.expectEqual(@as(usize, 2), hc.disk.?.entryCount());
    const heir = &hc.disk.?.entries.items[1];
    try testing.expectEqual(@as(u32, 4), heir.inherited_grown);
    try testing.expectEqual(@as(usize, 5), heir.grown.len);
}

test "DeepSeek live record: rolling back before a later image and flushing truncates the stored vision key to the images still covered (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    const a = testing.allocator;
    const io = std.testing.io;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    var tokens_buf: [700]u32 = undefined;
    const tokens = dsv41LongPrompt(&net, &tokens_buf, null, 0);
    const k1: u64 = 0x1111_2222_3333_4444;
    const k2: u64 = 0x5555_6666_7777_8888;
    const img1_at: u32 = 40;
    const img2_at: u32 = 580;
    const chain = [_]pc.MediaSpan{
        .{ .start = img1_at, .key = k1 },
        .{ .start = img2_at, .key = k2 },
    };

    var hc = try dsv41SplitCache(io, base, "dsv41-live-rollback-media", &net, 128);
    defer hc.deinit();
    dsv41_model.resetState(net.m);
    _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, tokens[0..540], .last));
    {
        var cp540 = try dsv41_prefix.captureShared(a, net.m, 540);
        defer cp540.deinit(a);
        try dsv41_prefix.liveOf(&hc).keep(a, net.m, &cp540, null);
    }
    _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, tokens[540..660], .last));
    {
        var cp660 = try dsv41_prefix.captureShared(a, net.m, 660);
        defer cp660.deinit(a);
        try dsv41_prefix.liveOf(&hc).keep(a, net.m, &cp660, null);
    }
    _ = try dsv41_prefix.publishLiveDsv41WithChain(&hc, net.m, tokens[0..660], false, .{ .key = k2, .start = img1_at }, &chain, kv_quant.KVQuantConfig.dense);

    // Roll back to 540 (before image 2 at 580), then flush without publishing (simulating a failed/cancelled turn).
    try dsv41_prefix.liveOf(&hc).rollback(a, net.m, 0, tokens[0..600]);
    try testing.expectEqual(k1, dsv41_prefix.liveOf(&hc).vision_key);
    dsv41_prefix.flushLiveDsv41(&hc, net.m, "handover");
    hc.disk.?.drainWriter();
    try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
    try testing.expectEqual(k1, hc.disk.?.entries.items[0].vision_key);

    // A follow-up with image 1 and a DIFFERENT image 2 restores all 540 tokens instead of dropping to image 1 (40).
    const k2_alt: u64 = 0x9999_AAAA_BBBB_CCCC;
    const alt_chain = [_]pc.MediaSpan{
        .{ .start = img1_at, .key = k1 },
        .{ .start = img2_at, .key = k2_alt },
    };
    dsv41_prefix.liveOf(&hc).clear(a);
    dsv41_model.resetState(net.m);
    var target = try KVCache.initWithConfig(a, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
    defer target.deinit();
    var moe: usize = 0;
    const res = try dsv41_prefix.lookupAndRestoreDsv41(&hc, &target, &moe, net.m, s, tokens[0..640], false, k2_alt, img1_at, &alt_chain, null, false);
    try testing.expectEqual(@as(usize, 540), res.matched);
}

test "DeepSeek write-through and decode point: one that stops before writing leaves no media chain for the next consumer (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    var hc = pc.HotPrefixCache.init(testing.allocator, 4);
    defer hc.deinit();
    const chain = [_]pc.MediaSpan{.{ .start = 8, .key = 0x1111_AAAA }};
    var cache = try KVCache.initWithConfig(testing.allocator, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
    defer cache.deinit();
    // No SSD tier: the write-through has nothing to write to (explicit CommitMeta carries no side-channel state on `hc`).
    dsv41_prefix.writeThroughDsv41WithMeta(&hc, net.m, &cache, net.ids[0..16], false, .{}, .{ .media_chain = &chain }, &.{}, .chunk);
    // The model stands at no position, so the point cannot be captured.
    try expectError(error.Dsv41CachePositionMismatch, dsv41_prefix.writeDecodePointDsv41WithMeta(&hc, &cache, net.m, net.ids[0..16], false, .{}, .{ .media_chain = &chain }));
}

test "DeepSeek seats: a short turn restored from a shared SSD system prompt does not let another conversation steal its seat over an empty seat, and rolling back below an unflushed tip flushes it to SSD first (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    const io = std.testing.io;
    const a = testing.allocator;
    const s = mlx.gpuStream();
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const base = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    var hc = try dsv41SplitCache(io, base, "dsv41-seat-shared-sys", &net, 128);
    defer hc.deinit();
    net.m.serves_rows = true;
    defer net.m.serves_rows = false;
    try dsv41_model.setSeats(net.m, 2);

    // Shared system prompt S (540 tokens) with SSD checkpoint at 512; Conv B and Conv C diverge at 540.
    const sys_len: usize = 540;
    const turn_len: usize = 560;
    var prompt_b: [turn_len]u32 = undefined;
    var prompt_c: [turn_len]u32 = undefined;
    for (0..sys_len) |i| {
        const tok = (net.ids[(i * 3 + 1) % net.ids.len] + 2) % 90;
        prompt_b[i] = tok;
        prompt_c[i] = tok;
    }
    for (sys_len..turn_len) |i| {
        prompt_b[i] = (net.ids[(i * 5 + 2) % net.ids.len] + 5) % 90;
        prompt_c[i] = (net.ids[(i * 7 + 3) % net.ids.len] + 11) % 90;
    }
    if (prompt_b[sys_len] == prompt_c[sys_len]) prompt_c[sys_len] = (prompt_c[sys_len] + 1) % 90;

    // Seed SSD with checkpoint at 512 over S.
    {
        var req_seed: dsv41_model.Request = .{};
        defer req_seed.deinit();
        const l = dsv41_model.lend(net.m, &req_seed);
        defer l.end();
        _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, prompt_b[0..512], .last));
        var cps = [1]SSMCheckpoint{try dsv41_prefix.captureShared(a, net.m, 512)};
        defer cps[0].deinit(a);
        var cache = try KVCache.initWithConfig(a, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
        defer cache.deinit();
        cache.step = 512;
        dsv41_prefix.writeThroughDsv41(&hc, net.m, &cache, prompt_b[0..512], false, .{}, &cps, .chunk);
        hc.disk.?.drainWriter();
        try testing.expectEqual(@as(usize, 1), hc.disk.?.entryCount());
    }

    // Conversation B takes empty seat 0, restores S at 512 from SSD (live.base == 512), prefills 512..560 with NO
    // prompt-added checkpoint past 512, generates 12 reply tokens, keeps its unflushed reply tip at 572, and parks.
    var b_full: [turn_len + 12]u32 = undefined;
    @memcpy(b_full[0..turn_len], &prompt_b);
    for (b_full[turn_len..], 0..) |*t, i| t.* = (net.ids[(i * 11 + 4) % net.ids.len] + 13) % 90;
    var want_tip: SSMCheckpoint = undefined;
    {
        var rb: dsv41_model.Request = .{};
        defer rb.deinit();
        dsv41_prefix.seatRequest(&hc, net.m, &rb, &prompt_b, false, .{}, 0);
        try testing.expectEqual(@as(?u8, 0), rb.seat);
        {
            const l = dsv41_model.lend(net.m, &rb);
            defer l.end();
            var target = try KVCache.initWithConfig(a, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
            defer target.deinit();
            var off: usize = 0;
            const res = try dsv41_prefix.lookupAndRestoreDsv41(&hc, &target, &off, net.m, s, &prompt_b, false, 0, null, &.{}, 9, false);
            try testing.expectEqual(@as(usize, 512), res.matched);
            try testing.expectEqual(@as(usize, 512), dsv41_prefix.lives(&hc).recs[0].base);
            _ = mlx.mlx_array_free(try dsv41_model.extend(net.m, b_full[512..], .last));
            want_tip = try dsv41_prefix.capture(a, net.m, b_full.len);
            try testing.expect(try dsv41_prefix.keepEndPointDsv41(&hc, net.m, b_full.len, null));
            _ = try dsv41_prefix.publishLiveDsv41(&hc, net.m, &b_full, false, .{}, target.config);
        }
        rb.reset();
    }
    defer want_tip.deinit(a);
    const rec0 = &dsv41_prefix.lives(&hc).recs[0];
    try testing.expectEqual(@as(usize, 512), rec0.base);
    try testing.expectEqual(@as(?usize, null), rec0.pointBelow(turn_len));
    try testing.expect(rec0.unflushed(&hc.disk.?));

    // Unrelated Conversation C shares S[0..540] (matching 512): must take EMPTY seat 1, NOT steal seat 0.
    {
        var rc: dsv41_model.Request = .{};
        defer rc.deinit();
        dsv41_prefix.seatRequest(&hc, net.m, &rc, &prompt_c, false, .{}, 0);
        try testing.expectEqual(@as(?u8, 1), rc.seat);
        rc.reset();
    }
    try testing.expectEqual(b_full.len, net.m.seats[0].req.state.?.n);
    try testing.expectEqual(b_full.len, rec0.tokens.len);

    // Part B: rolling back seat 0 strictly below its unflushed reply tip (572 -> 512) must flush 572 to SSD first.
    {
        var r_fork: dsv41_model.Request = .{};
        defer r_fork.deinit();
        dsv41_model.takeSeat(net.m, &r_fork, 0);
        defer r_fork.reset();
        const l = dsv41_model.lend(net.m, &r_fork);
        defer l.end();
        var target = try KVCache.initWithConfig(a, net.m.cfg.layers, kv_quant.KVQuantConfig.dense);
        defer target.deinit();
        var off: usize = 0;
        const res = try dsv41_prefix.lookupAndRestoreDsv41(&hc, &target, &off, net.m, s, &prompt_c, false, 0, null, &.{}, 9, false);
        try testing.expectEqual(@as(usize, 512), res.matched);
    }
    hc.disk.?.drainWriter();
    var saved_tip = false;
    for (hc.disk.?.entries.items) |*e| {
        if (std.mem.indexOfScalar(u32, e.ssm_positions, @intCast(b_full.len)) != null) saved_tip = true;
    }
    try testing.expect(saved_tip);
    try expectPointOnDisk(&hc, &net, &want_tip);
}

test "DeepSeek seats: a cancelled or failed take before publishLive leaves surviving parked seat.turn unchanged (DSV41_TINY)" {
    if (comptime !prefix_arch.has("dsv41")) return error.SkipZigTest;
    try mlx.requireGpu();
    const io = std.testing.io;
    const a = testing.allocator;
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var path_buf: [512]u8 = undefined;
    const base = path_buf[0..try tmp.dir.realPath(io, &path_buf)];
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    var hc = try dsv41SsdOnlyCache(io, base, "dsv41-turn-cancel");
    hc.seats_ram_enabled = true;
    hc.seat_ram_cap = 1 << 30;
    defer hc.deinit();
    net.m.serves_rows = true;
    defer net.m.serves_rows = false;
    try dsv41_model.setSeats(net.m, 1);

    const len = 600;
    var a_buf: [len]u32 = undefined;
    const turn_a = dsv41LongPrompt(&net, &a_buf, null, 0);
    var reply: [8]u32 = undefined;
    for (&reply, 0..) |*t, i| t.* = (net.ids[(i * 7 + 1) % net.ids.len] + 3) % 90;
    var tok_a: [len + reply.len]u32 = undefined;
    var ra: dsv41_model.Request = .{};
    defer ra.deinit();
    var want_a = try SeatTurn.run(&net, &hc, &ra, turn_a, &.{512}, &reply, &tok_a);
    want_a.deinit(a);
    ra.reset();

    const turn_before = net.m.seats[0].turn;
    try testing.expectEqual(@as(usize, len), turn_before.asked);

    // Follow-up B takes Seat 0, then cancels before lookup/publishLive.
    var b_buf: [tok_a.len + 40]u32 = undefined;
    @memcpy(b_buf[0..tok_a.len], &tok_a);
    for (b_buf[tok_a.len..], tok_a.len..) |*t, i| t.* = (net.ids[i % net.ids.len] + 5) % 90;

    const scheduler = @import("../scheduler.zig");
    const sched = @import("../arch/sched.zig");
    const model_registry = @import("../model_registry.zig");
    const dsv41_sched = @import("dsv41_sched.zig");
    var lm: model_registry.LoadedModel = undefined;
    lm.config = null;
    lm.handle = null;
    lm.prefix_cache = hc;
    defer {
        hc = lm.prefix_cache.?;
        lm.prefix_cache = null;
    }
    var slot = scheduler.Slot.initForTest(io, a, &lm);
    slot.bindCtxForTest();
    slot.request = try sched.NativeRequest.create(.dsv41, a, dsv41_model.Request{});
    defer if (slot.request) |*sr| sr.deinit();
    const rb = slot.request.?.as(.dsv41, dsv41_model.Request).?;

    dsv41_prefix.seatRequest(&lm.prefix_cache.?, net.m, rb, &b_buf, false, .{}, 0);
    try testing.expectEqual(@as(?u8, 0), rb.seat);
    var slot_view = sched.slotView(&slot, 0);
    dsv41_sched.parkState(&slot_view);
    rb.reset();

    try testing.expectEqual(turn_before, net.m.seats[0].turn);
    try testing.expectEqual(tok_a.len, net.m.seats[0].req.state.?.n);
    try testing.expect(dsv41_prefix.lives(&lm.prefix_cache.?).recs[0].ready);
}

test "dsv41 snapshotBackoff preserves TP1 default backoff and uses completion_backoff (1) when TP is active" {
    const dsv41_arch = @import("arch.zig");
    const prefill_plan = @import("../prefill_plan.zig");
    try testing.expectEqual(@as(usize, 1), dsv41_arch.completion_backoff);

    const arch_config = @import("../arch/config.zig");
    const MockTok = struct {
        opener: ?u32,
        pub fn specialTokenId(self: *const @This(), name: []const u8) ?u32 {
            if (std.mem.eql(u8, name, "<｜Assistant｜>")) return self.opener;
            return null;
        }
        fn lookup(self: *const @This()) arch_config.TokenLookup {
            return arch_config.TokenLookup.from(@This(), self);
        }
    };
    const tok_none: MockTok = .{ .opener = null };
    const tok_999: MockTok = .{ .opener = 999 };

    const raw_prompt = [_]u32{ 10, 20, 30, 40, 50, 60 };
    // TP1 keeps null so caller uses SSM_SNAPSHOT_BACKOFF (30).
    try testing.expectEqual(@as(?usize, null), dsv41_arch.snapshotBackoff(tok_none.lookup(), &raw_prompt));
    try testing.expectEqual(@as(?usize, null), dsv41_arch.snapshotBackoff(tok_999.lookup(), &raw_prompt));

    // When TP is active, missing special token or absent opener uses completion_backoff (1).
    try testing.expectEqual(@as(?usize, 1), dsv41_arch.snapshotBackoffWith(tok_none.lookup(), &raw_prompt, true));
    try testing.expectEqual(@as(?usize, 1), dsv41_arch.snapshotBackoffWith(tok_999.lookup(), &raw_prompt, true));
    try testing.expectEqual(
        @as(usize, 1),
        prefill_plan.snapshotBackoffOf(true, 4095, false, dsv41_arch.snapshotBackoffWith(tok_999.lookup(), &raw_prompt, true).?),
    );

    // Chat prompt with opener within decode width -> exact opener backoff (not clamped down to 1).
    const chat_prompt = [_]u32{ 10, 20, 999, 30, 40, 50 };
    try testing.expectEqual(@as(?usize, 3), dsv41_arch.snapshotBackoff(tok_999.lookup(), &chat_prompt));
    try testing.expectEqual(@as(?usize, 3), dsv41_arch.snapshotBackoffWith(tok_999.lookup(), &chat_prompt, true));
}

test "Sushi transfer capture and attach install the parked Cooler KV and release staging bytes (DSV41_TINY)" {
    const transfer = @import("../cache_transfer.zig");
    const migration = @import("dsv41_transfer.zig");
    const fixture = try dsv41_model_test.fixtureDir();
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    const entered = mlx.engine.enter(s);
    defer entered.end();
    const m = try dsv41_model_test.tinyModel(fixture, .{ .dspark = false }, s);
    defer m.deinit();
    const arch_sched = @import("../arch/sched.zig");
    var trunk: trunk_mod.Trunk = undefined;
    trunk.arch_state = .{};
    @import("dsv41_state.zig").of(&trunk).model = m;
    var cfg: model_mod.ModelConfig = (model_mod.ModelConfig{ .model_type = "deepseek_v41", .max_position_embeddings = 128, .config_sha256 = @splat(2), .cache_identity = .{ .pack_identity = @splat(2), .settings_key = @splat(4) } }).withOwnConfig(m.cfg);
    var lm: @import("../model_registry.zig").LoadedModel = undefined;
    lm.config = &cfg;
    lm.handle = @import("../arch/handle.zig").fixtureHandle(&trunk);
    lm.prefix_cache = pc.HotPrefixCache.initWithMem(testing.allocator, 0, 0);
    defer lm.prefix_cache.?.deinit();
    const ids = [_]u32{ 1, 2, 1 };
    try dsv41_model.reserveFor(m, ids.len);
    const logits = try dsv41_model.extend(m, &ids, .last);
    defer _ = mlx.mlx_array_free(logits);
    const live = &dsv41_prefix.records(&lm.prefix_cache.?)[0];
    try live.keepRestoredFromState(testing.allocator, m, ids.len, null);
    try live.publish(testing.allocator, m, &ids, false, 0, null);
    std.crypto.hash.sha2.Sha256.hash("source", &live.session_tag, .{});
    const Counter = struct {
        fn acquire(ctx: *anyopaque, n: u64) callconv(.c) @import("../err_name.zig").CResult {
            const held: *u64 = @ptrCast(@alignCast(ctx));
            held.* += n;
            return .success();
        }
        fn release(ctx: *anyopaque, n: u64) callconv(.c) void {
            const held: *u64 = @ptrCast(@alignCast(ctx));
            held.* -= n;
        }
    };
    var held: u64 = 0;
    const budget: transfer.Budget = .{ .ctx = &held, .acquire = Counter.acquire, .relinquish = Counter.release };
    {
        const snap = try migration.capture(arch_sched.loadedView(&lm), testing.allocator, "source", budget);
        defer snap.lease.release();
        defer testing.allocator.free(snap.payload);
        defer testing.allocator.free(snap.ids);
        const wire = try transfer.encode(testing.allocator, snap.identity, snap.ids, snap.payload);
        defer testing.allocator.free(wire);
        const view = try transfer.decode(wire, cfg.cache_identity.?);
        live.clear(testing.allocator);
        dsv41_model.resetState(m);
        try migration.attach(arch_sched.loadedView(&lm), "destination", view, budget, null);
        try testing.expectEqual(ids.len, m.dec_state.?.n);
        try testing.expectEqualSlices(u32, &ids, live.tokens);
        const point = (try live.pick(m, &.{ 1, 2, 1, 3 }, false, 4)) orelse return error.ImportedPrefixMiss;
        try testing.expectEqual(ids.len, live.points.items[point].pos);
        const again = try migration.capture(arch_sched.loadedView(&lm), testing.allocator, "destination", budget);
        defer again.lease.release();
        defer testing.allocator.free(again.payload);
        defer testing.allocator.free(again.ids);
        try testing.expectEqualSlices(u8, snap.payload, again.payload);
    }
    try testing.expectEqual(@as(u64, 0), held);
}

test "Sushi transfer capture and attach preserve media identity and chain across boxes (DSV41_TINY)" {
    const transfer = @import("../cache_transfer.zig");
    const migration = @import("dsv41_transfer.zig");
    const fixture = try dsv41_model_test.fixtureDir();
    try mlx.requireGpu();
    const was = mlx.engine.enabled;
    mlx.engine.enabled = true;
    defer @import("../test_support.zig").restoreEngine(was);
    const s = mlx.engine.stream();
    const entered = mlx.engine.enter(s);
    defer entered.end();
    const m = try dsv41_model_test.tinyModel(fixture, .{ .on_engine = true, .dspark = false }, s);
    defer m.deinit();
    const arch_sched = @import("../arch/sched.zig");
    var trunk: trunk_mod.Trunk = undefined;
    trunk.arch_state = .{};
    @import("dsv41_state.zig").of(&trunk).model = m;
    var cfg: model_mod.ModelConfig = (model_mod.ModelConfig{ .model_type = "deepseek_v41", .max_position_embeddings = 128, .config_sha256 = @splat(2), .cache_identity = .{ .pack_identity = @splat(2), .settings_key = @splat(4) } }).withOwnConfig(m.cfg);
    var lm: @import("../model_registry.zig").LoadedModel = undefined;
    lm.config = &cfg;
    lm.handle = @import("../arch/handle.zig").fixtureHandle(&trunk);
    lm.prefix_cache = pc.HotPrefixCache.initWithMem(testing.allocator, 0, 0);
    defer lm.prefix_cache.?.deinit();
    const ids = [_]u32{ 1, 2, 1, 3 };
    try dsv41_model.reserveFor(m, ids.len);
    const logits = try dsv41_model.extend(m, &ids, .last);
    defer _ = mlx.mlx_array_free(logits);
    const chain = [_]pc.MediaSpan{
        .{ .start = 1, .len = 1, .key = 0x1111_2222_3333_4444 },
        .{ .start = 2, .len = 1, .key = 0xaaaa_bbbb_cccc_dddd },
    };
    const live = &dsv41_prefix.records(&lm.prefix_cache.?)[0];
    try live.keepRestoredFromState(testing.allocator, m, ids.len, null);
    try live.publishWithChain(testing.allocator, m, &ids, true, chain[1].key, 1, &chain);
    std.crypto.hash.sha2.Sha256.hash("source-media", &live.session_tag, .{});
    const Counter = struct {
        fn acquire(ctx: *anyopaque, n: u64) callconv(.c) @import("../err_name.zig").CResult {
            const held: *u64 = @ptrCast(@alignCast(ctx));
            held.* += n;
            return .success();
        }
        fn release(ctx: *anyopaque, n: u64) callconv(.c) void {
            const held: *u64 = @ptrCast(@alignCast(ctx));
            held.* -= n;
        }
    };
    var held: u64 = 0;
    const budget: transfer.Budget = .{ .ctx = &held, .acquire = Counter.acquire, .relinquish = Counter.release };
    {
        const snap = try migration.capture(arch_sched.loadedView(&lm), testing.allocator, "source-media", budget);
        defer snap.lease.release();
        defer testing.allocator.free(snap.payload);
        defer testing.allocator.free(snap.ids);
        const wire = try transfer.encode(testing.allocator, snap.identity, snap.ids, snap.payload);
        defer testing.allocator.free(wire);
        const view = try transfer.decode(wire, cfg.cache_identity.?);
        live.clear(testing.allocator);
        dsv41_model.resetState(m);
        try migration.attach(arch_sched.loadedView(&lm), "destination-media", view, budget, null);
        try testing.expectEqual(ids.len, m.dec_state.?.n);
        try testing.expectEqualSlices(u32, &ids, live.tokens);
        try testing.expectEqual(chain[1].key, live.vision_key);
        try testing.expectEqual(@as(?u32, 1), live.media_start);
        try testing.expectEqualSlices(pc.MediaSpan, &chain, live.media_chain);
        // Verify exact prefix-cache keying on the attached record: same media and appended media hit,
        // while text-only and mismatched image 2 cannot cross media_start.
        const follow_ids = [_]u32{ 1, 2, 1, 3, 2 };
        const same_rule: pc.MediaRule = .{ .vision_key = chain[1].key, .media_start = 1, .chain = &chain };
        const same_cap = same_rule.limits().ceilingFor(live.vision_key, live.media_start);
        try testing.expectEqual(@as(?usize, 0), try live.pick(m, &follow_ids, true, same_cap));
        const chain3 = [_]pc.MediaSpan{
            chain[0],
            chain[1],
            .{ .start = 4, .len = 1, .key = 0x5555_6666_7777_8888 },
        };
        const ext_rule: pc.MediaRule = .{ .vision_key = chain3[2].key, .media_start = 1, .chain = &chain3 };
        const ext_cap = ext_rule.limits().ceilingFor(live.vision_key, live.media_start);
        try testing.expectEqual(@as(?usize, 0), try live.pick(m, &follow_ids, true, ext_cap));
        const text_rule: pc.MediaRule = .{};
        try testing.expectEqual(@as(?usize, null), try live.pick(m, &follow_ids, true, text_rule.limits().ceilingFor(live.vision_key, live.media_start)));
        const alt_chain = [_]pc.MediaSpan{
            chain[0],
            .{ .start = 2, .len = 1, .key = 0xdead_beef_cafe_0001 },
        };
        const alt_rule: pc.MediaRule = .{ .vision_key = alt_chain[1].key, .media_start = 1, .chain = &alt_chain };
        try testing.expectEqual(@as(?usize, null), try live.pick(m, &follow_ids, true, alt_rule.limits().ceilingFor(live.vision_key, live.media_start)));
        const again = try migration.capture(arch_sched.loadedView(&lm), testing.allocator, "destination-media", budget);
        defer again.lease.release();
        defer testing.allocator.free(again.payload);
        defer testing.allocator.free(again.ids);
        try testing.expectEqualSlices(u8, snap.payload, again.payload);
    }
    try testing.expectEqual(@as(u64, 0), held);
}

test "Sushi parkExportsForUnload archives multi-seat Cooler sessions on evicting model (DSV41_TINY)" {
    const adaptive = @import("../adaptive_serving.zig");
    const scheduler_mod = @import("../scheduler.zig");
    const fixture = try dsv41_model_test.fixtureDir();
    try mlx.requireGpu();
    const s = mlx.engine.stream();
    const entered = mlx.engine.enter(s);
    defer entered.end();
    const m = try dsv41_model_test.tinyModel(fixture, .{ .dspark = false }, s);
    defer m.deinit();
    m.serves_rows = true;
    try dsv41_model.setSeats(m, 2);
    var trunk: trunk_mod.Trunk = undefined;
    trunk.arch_state = .{};
    @import("dsv41_state.zig").of(&trunk).model = m;
    var cfg: model_mod.ModelConfig = (model_mod.ModelConfig{ .model_type = "deepseek_v41", .max_position_embeddings = 128, .config_sha256 = @splat(2), .cache_identity = .{ .pack_identity = @splat(2), .settings_key = @splat(4) } }).withOwnConfig(m.cfg);

    var sch = scheduler_mod.Scheduler.initForTest(testing.io, testing.allocator);
    sch.registry = try @import("../model_registry.zig").ModelRegistry.init(testing.allocator, testing.io, null, 2, 0, null);
    defer sch.registry.deinit();
    const model_a = try sch.registry.registerStub("model-a", "/a", 1);
    sch.registry.default_id = "model-a";
    sch.registry.default_source = .explicit;
    model_a.config = &cfg;
    trunk.arch = .dsv41;
    model_a.handle = @import("../arch/handle.zig").handleOf(&trunk);
    model_a.prefix_cache = pc.HotPrefixCache.initWithMem(testing.allocator, 0, 0);
    defer {
        if (model_a.prefix_cache) |*hc| hc.deinit();
        model_a.prefix_cache = null;
        model_a.config = null;
        model_a.handle = null;
    }

    const sessions = [_]struct { name: []const u8, ids: []const u32 }{
        .{ .name = "seat-a", .ids = &.{ 1, 2, 1 } },
        .{ .name = "seat-b", .ids = &.{ 2, 1, 2, 1 } },
    };
    for (sessions, 0..) |sess, i| {
        var req: dsv41_model.Request = .{};
        dsv41_model.takeSeat(m, &req, i);
        {
            const lent = dsv41_model.lend(m, &req);
            defer lent.end();
            try dsv41_model.reserveFor(m, sess.ids.len);
            const logits = try dsv41_model.extend(m, sess.ids, .last);
            _ = mlx.mlx_array_free(logits);
            const live = &dsv41_prefix.records(&model_a.prefix_cache.?)[i];
            try live.keepRestoredFromState(testing.allocator, m, sess.ids.len, null);
            try live.publish(testing.allocator, m, sess.ids, false, 0, null);
            std.crypto.hash.sha2.Sha256.hash(sess.name, &live.session_tag, .{});
        }
        req.reset();
    }

    sch.registry.mutex.lockUncancelable(testing.io);
    sch.registry.markReadyLocked(model_a, 1);
    sch.registry.markEvictingLocked(model_a);
    sch.registry.mutex.unlock(testing.io);

    var rt: adaptive.Runtime = undefined;
    rt.init(&sch, .{ .transfer_key = .{ .sha256 = @splat(0x7a) } });
    defer {
        rt.parked_exports.deinit(testing.io);
        rt.manager.deinit(testing.io);
    }

    rt.parkExportsForUnload(model_a);
    model_a.handle = null;
    sch.registry.mutex.lockUncancelable(testing.io);
    sch.registry.finalizeEvictionLocked(model_a);
    sch.registry.mutex.unlock(testing.io);

    const transfer = @import("../cache_transfer.zig");
    const svc = adaptive.service(&rt);
    var export_id: transfer.Identity = undefined;
    try svc.export_identity.?(svc.ctx, &export_id).unwrap();
    try testing.expectEqualDeep(cfg.cache_identity.?, export_id);
    const alloc = testing.allocator;
    for (sessions) |sess| {
        var snap: transfer.Snapshot = undefined;
        try svc.export_session(svc.ctx, &alloc, sess.name.ptr, sess.name.len, true, 5000, &snap).unwrap();
        defer {
            snap.lease.release();
            testing.allocator.free(snap.ids);
            testing.allocator.free(snap.payload);
        }
        try testing.expectEqualSlices(u32, sess.ids, snap.ids);
        try testing.expect(snap.payload.len > 0);
    }
}

test "issue 1198: attachPrefixCache on DeepSeek-V4.1 with kv_offload_active + disk + mem engages SSD-first and skips dead RAM snapshot tier" {
    const prefix_attach = @import("../model_load/prefix_attach.zig");
    const arch_config = @import("../arch/config.zig");
    const own_box = try arch_config.releaseOwnBox("dsv41") orelse return error.SkipZigTest;
    // (a) --kv-offload on --prefix-cache-disk 100GB --prefix-cache-mem 2GB (exact issue #1198 flags):
    //     kvp_required is true, so snapshot RAM retention is disabled and SSD-first engages.
    {
        var f: prefix_attach.AttachFixture = undefined;
        try f.init();
        defer f.deinit();
        f.config.model_type = "deepseek_v41";
        f.config.own_cfg = own_box;
        f.config.kv_offload_active = true;
        f.setPlan(true, 2 << 30, 100 << 30);
        var s = prefix_attach.AttachFixture.settings();
        s.ssm_checkpoint_stride = 512;
        prefix_attach.attachPrefixCache(testing.allocator, testing.io, f.entry, s, .load);

        const hc = &f.entry.prefix_cache.?;
        const disk = &hc.disk.?;
        try testing.expect(disk.kvp_required);
        try testing.expect(hc.ssd_first);
        try testing.expect(disk.ssd_first);
        try testing.expect(!hc.ram_enabled);
        try testing.expect(!hc.lazy_disk_persist);
        try testing.expect(!f.config.prefix_cache.ram_active);
        try testing.expectEqual(@as(u32, 160), disk.ssm_max_per_entry);
        try testing.expectEqual(trunk_mod.ThinPolicy.min_span_recency, disk.cp_thin);
    }
    // (b) Contrast: --kv-offload off with the same disk + mem flags keeps RAM retention and non-SSD-first.
    {
        var f: prefix_attach.AttachFixture = undefined;
        try f.init();
        defer f.deinit();
        f.config.model_type = "deepseek_v41";
        f.config.own_cfg = own_box;
        f.config.kv_offload_active = false;
        f.setPlan(true, 2 << 30, 100 << 30);
        var s = prefix_attach.AttachFixture.settings();
        s.ssm_checkpoint_stride = 512;
        prefix_attach.attachPrefixCache(testing.allocator, testing.io, f.entry, s, .load);

        const hc = &f.entry.prefix_cache.?;
        const disk = &hc.disk.?;
        try testing.expect(!disk.kvp_required);
        try testing.expect(!hc.ssd_first);
        try testing.expect(hc.ram_enabled);
        try testing.expect(f.config.prefix_cache.ram_active);
    }
    // (c) Contrast: --kv-offload on --prefix-cache-disk off --prefix-cache-mem 2GB keeps RAM-only mode.
    {
        var f: prefix_attach.AttachFixture = undefined;
        try f.init();
        defer f.deinit();
        f.config.model_type = "deepseek_v41";
        f.config.own_cfg = own_box;
        f.config.kv_offload_active = true;
        f.setPlan(true, 2 << 30, 0);
        var s = prefix_attach.AttachFixture.settings();
        s.ssm_checkpoint_stride = 512;
        prefix_attach.attachPrefixCache(testing.allocator, testing.io, f.entry, s, .load);

        const hc = &f.entry.prefix_cache.?;
        try testing.expect(hc.disk == null);
        try testing.expect(!hc.ssd_first);
        try testing.expect(hc.ram_enabled);
        try testing.expect(f.config.prefix_cache.ram_active);
    }
}

test "dsv41 comp_i8 disables effective offload in bill, grown spec, namespace, and checkpoint capture" {
    const dsv41_bill = @import("dsv41_bill.zig");
    const cfg_mod = @import("dsv41_config.zig");
    const io = std.testing.io;
    const a = testing.allocator;

    var own = cfg_mod.Config{ .head_dim = 512, .layers = 2, .kv_sources = 1, .index_sources = 1, .index_head_dim = 128, .index_topk = 64 };
    own.ratios[0] = 2;
    own.comp_i8 = true;
    var mc = model_mod.ModelConfig{ .model_type = "deepseek_v41", .kv_offload_active = true };
    mc.setOwnConfig(own);

    // 1. spillBytesPerRequest must be 0 when comp_i8 disables offload geometry.
    try testing.expectEqual(@as(u64, 0), dsv41_bill.kv_offload.spillBytesPerRequest(&mc, 8, 4096));

    // 2. setDiskGrownSpecWithExtra must keep kvp_required == false and non-zero ls.comp divisor.
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var buf: [512]u8 = undefined;
    const base = buf[0..try tmp.dir.realPath(io, &buf)];
    var disk = try kv_disk_cache.DiskTier.init(a, io, base, "dsv41-comp-i8-no-offload", 0, 128);
    defer disk.deinit();
    try dsv41_prefix.setDiskGrownSpecWithExtra(a, &mc, &disk, 0);
    try testing.expect(!disk.kvp_required);
    try testing.expect(disk.grown.?.divs[4 * 0 + 2] != 0);

    // 3. diskLayoutKeyWithLoop must omit -kvoff2 when comp_i8 disables offload, and
    // 4. captureCheckpoint(..., to_ssd=false) must keep ls.comp.
    if (comptime !prefix_arch.has("dsv41")) return;
    try mlx.requireGpu();
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    net.m.cfg.comp_i8 = true;
    net.m.kv_offload = null;
    mc.setOwnConfig(net.m.cfg);
    var xfm: trunk_mod.Trunk = .{ .config = mc, .allocator = a, .cache = undefined };
    const dsv41_state = @import("dsv41_state.zig");
    dsv41_state.of(&xfm).model = net.m;
    const key = (try dsv41_prefix.diskLayoutKeyWithLoop(a, &mc, "", &xfm, .{})).?;
    defer a.free(key);
    try testing.expect(std.mem.indexOf(u8, key, "-kvoff2") == null);

    var ctx: trunk_mod.ForwardCtx = undefined;
    ctx.arch_ctx = .{};
    dsv41_state.ctxOf(&ctx).request = null;
    const cp_opt = try dsv41_prefix.captureCheckpoint(a, &xfm, &ctx, 0, false);
    try testing.expect(cp_opt != null);
    var cp = cp_opt.?;
    defer cp.deinit(a);
    // Non-offloaded capture retains ls.comp on KV-source layers (layer 0 -> slot 2).
    const full_cp = try dsv41_prefix.capture(a, net.m, 0);
    defer {
        var fcp = full_cp;
        fcp.deinit(a);
    }
    try testing.expectEqual(full_cp.layers[2].conv_state.ctx != null, cp.layers[2].conv_state.ctx != null);
}

test "dsv41 borrowCheckpoint lends released point at current step and declines stale pos or offload" {
    const a = testing.allocator;
    var mc: @import("../model.zig").ModelConfig = .{ .model_type = "deepseek_v41" };
    if (comptime !prefix_arch.has("dsv41")) return;
    try mlx.requireGpu();
    var net: Dsv41Net = undefined;
    try net.load();
    defer net.deinit();
    net.m.cfg.comp_i8 = true;
    net.m.kv_offload = null;
    mc.setOwnConfig(net.m.cfg);
    var xfm: trunk_mod.Trunk = .{ .config = mc, .allocator = a, .cache = undefined };
    const dsv41_state = @import("dsv41_state.zig");
    dsv41_state.of(&xfm).model = net.m;
    var ctx: trunk_mod.ForwardCtx = undefined;
    ctx.arch_ctx = .{};
    dsv41_state.ctxOf(&ctx).request = null;

    var released: trunk_mod.SSMCheckpoint = .{ .pos = 0, .layers = &.{}, .released = true };
    // Before any state exists on `net.m`, `borrowCheckpoint` returns null cleanly.
    try testing.expect((try dsv41_prefix.borrowCheckpoint(a, &xfm, &ctx, &released)) == null);

    // Initialize state at step 0 (mirroring a request holding a live state after prefill).
    var seed = (try dsv41_prefix.captureCheckpoint(a, &xfm, &ctx, 0, false)).?;
    seed.deinit(a);

    const borrowed = try dsv41_prefix.borrowCheckpoint(a, &xfm, &ctx, &released);
    try testing.expect(borrowed != null);
    var cp = borrowed.?;
    defer cp.deinit(a);
    try testing.expectEqual(@as(usize, 0), cp.pos);

    var stale: trunk_mod.SSMCheckpoint = .{ .pos = 4096, .layers = &.{}, .released = true };
    try testing.expect((try dsv41_prefix.borrowCheckpoint(a, &xfm, &ctx, &stale)) == null);

    net.m.cfg.comp_i8 = false;
    xfm.config.kv_offload_active = true;
    try testing.expect((try dsv41_prefix.borrowCheckpoint(a, &xfm, &ctx, &released)) == null);
}
