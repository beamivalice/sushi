//! A conversation's live restore points as the SSD tier sees them: the points an arch's live record keeps of the state
//! it parks (each a position and the tier entry it was written to), which of them are only in RAM, and the writes that
//! take them there. What a point holds is the arch's; a point here is any struct with `pos: usize` and
//! `disk_id: ?u64`.
const std = @import("std");
const mlx = @import("tensor.zig");
const trunk = @import("trunk.zig");
const kv_quant = @import("kv_quant.zig");
const kv_disk_cache = @import("kv_disk_client.zig");
const pc = @import("prefix_cache_client.zig");
const prefix_controller = @import("arch/prefix_controller.zig");

const DiskTier = kv_disk_cache.DiskTier;

/// Whether the tier holds the point at `pos` where it was put (`disk_id`): its budget, a cache clear or a poisoned read
/// remove entries.
pub fn onDisk(disk_id: ?u64, pos: usize, disk: ?*const DiskTier) bool {
    const id = disk_id orelse return false;
    return (disk orelse return false).holdsPoint(id, pos);
}

/// Records the tier entry `id` on each point of `points` it now holds.
pub fn markOnDisk(points: anytype, disk: *const DiskTier, id: u64) void {
    for (points) |*p| {
        if (disk.holdsPoint(id, p.pos)) p.disk_id = id;
    }
}

/// Whether any flush-eligible point of `points` is only in RAM, not on `disk`, given the record's rollback `base`.
/// Uses the same grown-grid selection as `flush` so points skipped as superseded/below-grid never leave a record dirty.
pub fn anyUnflushedFrom(points: anytype, base: usize, disk: ?*const DiskTier) bool {
    const grid: usize = if (disk) |d| gridSpan(d) else 0;
    for (0..points.len) |i| {
        if (prefix_controller.shouldFlushPoint(points, i, base, 0, std.math.maxInt(usize), grid, prefix_controller.flush_off_grid_cap, disk, onDisk)) {
            return true;
        }
    }
    return false;
}

/// Where in its request a write-through stands: after a prefill chunk, at the prompt's end, or inside the reply (a
/// thought's point, the reply's end).
pub const Stage = enum {
    chunk,
    prompt_end,
    shared_prompt,
    decode,

    pub fn prefill(prompt_end: bool, shared: bool) Stage {
        if (!prompt_end) return .chunk;
        return if (shared) .shared_prompt else .prompt_end;
    }

    /// The position of the one point off the grid this write may take to the tier, for a request `seated` or not.
    pub fn tip(stage: Stage, seated: bool, top: usize) ?usize {
        if (stage == .shared_prompt) return top;
        return if (seated or stage == .chunk) null else top;
    }
};

/// The tier's row-segment grid, 0 where its points are stored whole.
pub fn gridSpan(disk: *const DiskTier) usize {
    return if (disk.grown) |g| g.span else 0;
}

/// Releases the stored points of `cps` off the row-segment grid of `span` tokens: their rows past the last segment
/// would be written again by the next point. The one exception is `tip`, the point at the end of a prompt or a reply
/// whose request keeps no live record, or a prompt another request needs now (`Stage.tip`). A prefill chunk's point
/// off the grid is never written, whoever the request is. True when a point is left to write.
pub fn releaseOffGrid(span: usize, cps: []trunk.SSMCheckpoint, tip: ?usize) bool {
    var pending = false;
    for (cps) |*cp| {
        if (!cp.isReleased() and span != 0 and cp.pos % span != 0 and cp.pos != tip) cp.release();
        pending = pending or !cp.isReleased();
    }
    return pending;
}

/// What one write took to the tier: the bytes its points and segments staged, and the entry it stored.
pub const Written = struct { bytes: u64, id: ?u64 };

/// `cps` written over `tokens` as the cache's write-through writes a prefill's (`writeThroughHybrid`), the rows below
/// `base` the restore's or rollback's, which the tier links from the entry they came from (`DiskTier.rows_base`).
pub fn write(
    hc: *pc.HotPrefixCache,
    kv_entries: []const trunk.KVCacheEntry,
    config: kv_quant.KVQuantConfig,
    tokens: []const u32,
    has_tools: bool,
    media: pc.MediaStamp,
    media_chain: []const pc.MediaSpan,
    restored: ?kv_disk_cache.RestoredRows,
    cps: []trunk.SSMCheckpoint,
    base: usize,
    s: mlx.mlx_stream,
) Written {
    const d = if (hc.disk) |*dd| dd else return .{ .bytes = 0, .id = null };
    const before = d.point_bytes_written;
    d.last_store_id = null;
    d.rows_base = @intCast(@min(base, std.math.maxInt(u32)));
    defer d.rows_base = std.math.maxInt(u32);
    hc.writeThroughHybridWithChain(kv_entries, config, tokens, has_tools, media, media_chain, restored, cps, &.{}, std.math.maxInt(u64), s);
    return .{ .bytes = d.point_bytes_written -| before, .id = d.last_store_id };
}

/// A live record's text and media, as a flush labels the points it writes.
pub const Record = struct {
    tokens: []const u32,
    has_tools: bool,
    vision_key: u64,
    media_start: ?usize,
    media_chain: []const pc.MediaSpan = &.{},
    restored: ?kv_disk_cache.RestoredRows = null,
    /// Rows below this position are a restore's or a rollback's (`write`).
    base: usize,
};

/// What a flush took to the tier.
pub const Flushed = struct { points: usize = 0, top: usize = 0, bytes: u64 = 0, id: ?u64 = null };

/// Writes the flush-eligible points of `points` (`prefix_controller.shouldFlushPoint`: all unflushed on-grid
/// points plus up to `flush_off_grid_cap` newest off-grid points above the highest grid point and `base_tip`)
/// that are at or past the tier's floor and at most `covered` (the tokens the record and the state both hold),
/// each captured as a stored point by `ctx.capture(allocator, point)`; `ctx.prepare(cache)` readies the KV cache
/// of `layers` layers at `quant` the record is written over (its rows to the top point). The points of `points`
/// the tier then holds are marked. A point that will not capture is skipped with a line.
pub fn flush(ctx: anytype, hc: *pc.HotPrefixCache, points: anytype, rec: Record, covered: usize, layers: u32, quant: kv_quant.KVQuantConfig, s: mlx.mlx_stream, comptime tag: []const u8) Flushed {
    const log = @import("log.zig");
    const d = if (hc.disk) |*dd| dd else return .{};
    const allocator = hc.allocator;
    const cap = @min(covered, rec.tokens.len);
    var cps: std.ArrayList(trunk.SSMCheckpoint) = .empty;
    defer {
        for (cps.items) |*cp| cp.deinit(allocator);
        cps.deinit(allocator);
    }
    const grid = gridSpan(d);
    for (points, 0..) |*p, idx| {
        if (!prefix_controller.shouldFlushPoint(points, idx, rec.base, kv_disk_cache.MIN_PERSIST_TOKENS, cap, grid, prefix_controller.flush_off_grid_cap, @as(?*const DiskTier, d), onDisk)) continue;
        var cp = ctx.capture(allocator, p) catch |err| {
            log.warn("  " ++ tag ++ " live point at {d} not flushed: {s}\n", .{ p.pos, @errorName(err) });
            continue;
        };
        cps.append(allocator, cp) catch {
            cp.deinit(allocator);
            continue;
        };
    }
    if (cps.items.len == 0) return .{};
    std.sort.insertion(trunk.SSMCheckpoint, cps.items, {}, struct {
        fn lt(_: void, a: trunk.SSMCheckpoint, b: trunk.SSMCheckpoint) bool {
            return a.pos < b.pos;
        }
    }.lt);
    var kept: usize = 0;
    for (cps.items) |cp| {
        if (kept > 0 and cps.items[kept - 1].pos == cp.pos) {
            cps.items[kept - 1].deinit(allocator);
            cps.items[kept - 1] = cp;
        } else {
            cps.items[kept] = cp;
            kept += 1;
        }
    }
    cps.items.len = kept;
    const top = cps.items[cps.items.len - 1].pos;
    var cache = trunk.KVCache.initWithConfig(allocator, layers, quant) catch return .{};
    defer cache.deinit();
    cache.step = top;
    ctx.prepare(&cache) catch |err| {
        log.warn("  " ++ tag ++ " live points not flushed, rows not marked: {s}\n", .{@errorName(err)});
        return .{};
    };
    const media = pc.truncatedMediaKey(rec.media_chain, rec.vision_key, rec.media_start, top);
    const w = write(hc, cache.entries, cache.config, rec.tokens[0..top], rec.has_tools, media, rec.media_chain, rec.restored, cps.items, rec.base, s);
    if (w.id) |id| markOnDisk(points, d, id);
    return .{ .points = cps.items.len, .top = top, .bytes = w.bytes, .id = w.id };
}

test "a write-through shares off-grid tips for unseated requests or waiting siblings, never after a prefill chunk" {
    const t = std.testing;
    const Case = struct { stage: Stage, seated: bool, written: []const usize };
    for ([_]Case{
        .{ .stage = Stage.prefill(false, true), .seated = true, .written = &.{8192} },
        .{ .stage = .chunk, .seated = false, .written = &.{8192} },
        .{ .stage = Stage.prefill(true, false), .seated = true, .written = &.{8192} },
        .{ .stage = Stage.prefill(true, true), .seated = true, .written = &.{ 8192, 12288 } },
        .{ .stage = .prompt_end, .seated = false, .written = &.{ 8192, 12288 } },
        .{ .stage = .decode, .seated = false, .written = &.{ 8192, 12288 } },
        .{ .stage = .decode, .seated = true, .written = &.{8192} },
    }) |c| {
        // Points at 4096 (a chunk's, off the grid), 8192 (on it) and 12288 (the write's top, off it).
        var cps = [_]trunk.SSMCheckpoint{ .{ .pos = 4096, .layers = &.{} }, .{ .pos = 8192, .layers = &.{} }, .{ .pos = 12288, .layers = &.{} } };
        try t.expectEqual(true, releaseOffGrid(8192, &cps, c.stage.tip(c.seated, 12288)));
        var n: usize = 0;
        for (cps) |cp| if (!cp.isReleased()) {
            try t.expectEqual(c.written[n], cp.pos);
            n += 1;
        };
        try t.expectEqual(c.written.len, n);
    }
    // A tier that stores its points whole has no grid, and a write with nothing left says so.
    var whole = [_]trunk.SSMCheckpoint{.{ .pos = 4096, .layers = &.{} }};
    try t.expectEqual(true, releaseOffGrid(0, &whole, null));
    try t.expectEqual(false, releaseOffGrid(8192, &whole, null));
}
