const std = @import("std");
const engram = @import("../engram.zig");
const expectError = @import("../test_expect.zig").expectError;
const t = std.testing;
const a = t.allocator;
const Table = engram.Table;
const ids = [_]u32{ 6, 3, 8, 4, 1, 6, 7, 5, 0, 2, 0, 6 };
const unique = 9;
const max_ranks = 4;

const Round = struct {
    payloads: [max_ranks][unique * 66]u8 = undefined,
    lengths: [max_ranks]usize = undefined,
    arrived: std.atomic.Value(usize) = .init(0),
    ready: std.Io.Event = .unset,
};

const World = struct {
    size: u32,
    rounds: [8]Round = @splat(.{}),
};

const Case = enum { cold, asymmetric, prefetch, failed_read, evicted, failed_deferred };

const Rank = struct {
    world: *World,
    index: u32,
    source: Table,
    want: Table.Raw,
    mode: Case,
    round: usize = 0,
    caller: std.Thread.Id = undefined,
    failure: ?anyerror = null,

    fn gather(ctx: ?*anyopaque, allocator: std.mem.Allocator, local: []const u8, max_peer_bytes: usize, offsets: *[8]usize, lengths: *[8]usize) anyerror![]u8 {
        if (local.len > max_peer_bytes) return error.OversizedPayload;
        const self: *Rank = @ptrCast(@alignCast(ctx.?));
        if (std.Thread.getCurrentId() != self.caller) return error.CollectiveOnWorker;
        if (self.round >= self.world.rounds.len) return error.ExtraCollective;
        const r = &self.world.rounds[self.round];
        self.round += 1;
        if (local.len > r.payloads[self.index].len) return error.OversizedPayload;
        @memcpy(r.payloads[self.index][0..local.len], local);
        r.lengths[self.index] = local.len;
        if (r.arrived.fetchAdd(1, .acq_rel) + 1 == self.world.size) r.ready.set(t.io);
        try r.ready.waitTimeout(t.io, .{ .duration = .{ .raw = .fromSeconds(3), .clock = .awake } });
        var total: usize = 0;
        for (0..self.world.size) |i| {
            offsets[i] = total;
            lengths[i] = r.lengths[i];
            total += lengths[i];
        }
        const out = try allocator.alloc(u8, total);
        for (0..self.world.size) |i| @memcpy(out[offsets[i]..][0..lengths[i]], r.payloads[i][0..lengths[i]]);
        return out;
    }

    fn entry(self: *Rank) void {
        self.exercise() catch |err| {
            self.failure = err;
        };
    }

    fn exercise(self: *Rank) !void {
        self.caller = std.Thread.getCurrentId();
        const exchange: engram.ShardExchange = .{ .rank = self.index, .size = self.world.size, .ctx = self, .all_gather = gather };
        var reads: std.atomic.Value(u64) = .init(0);
        var cache = try engram.RowCache.init(a, 32, self.source.w_row, self.source.sdim);
        defer cache.deinit();
        var table = self.source;
        table.cache = &cache;
        table.rows_read = &reads;
        if (self.mode == .evicted or self.mode == .failed_deferred) {
            (try table.read(a, &ids)).deinit(a);
            reads.store(0, .monotonic);
            const pf = try engram.Prefetch.startSharded(null, a, &.{&table}, &.{.{ .at = 0, .len = ids.len, .ids = &ids }}, 1, ids.len, exchange);
            defer pf.finish();
            const start = std.Io.Timestamp.now(t.io, .awake);
            while (!pf.finished()) {
                if (start.untilNow(t.io, .awake).nanoseconds >= 3 * std.time.ns_per_s) return error.PrefetchTimeout;
                try std.Thread.yield();
            }
            if (self.index == 1) {
                var other: [32]u32 = undefined;
                var positions: [32]u32 = undefined;
                for (&other, &positions, 0..) |*id, *pos, i| {
                    id.* = @intCast(100 + i);
                    pos.* = @intCast(i);
                }
                // Two passes satisfy RowCache's 2-hit scan-resistant doorkeeper so all 32 slots evict.
                for (0..2) |_| {
                    cache.insert(&other, &positions, &(@as([32 * 64]u8, @splat(0))), &(@as([32 * 2]u8, @splat(0))));
                }
                if (self.mode == .failed_deferred) table.rows = 0;
            }
            if (self.mode == .failed_deferred) {
                try expectError(error.EngramRead, pf.exchangeChunk(0));
                return;
            }
            try pf.exchangeChunk(0);
            const recovered = try pf.take(0, 0, 0);
            defer recovered.deinit(a);
            try self.expectRows(recovered);
            try t.expectEqual(@as(u64, if (self.index == 1) unique / 2 else 0), reads.load(.monotonic));
            return;
        }
        const owned = (unique + self.world.size - 1 - self.index) / self.world.size;
        var expected_reads: u64 = owned;
        if (self.mode == .asymmetric and self.index < 2) {
            const warm: []const u32 = if (self.index == 0) &ids else &.{1};
            (try table.read(a, warm)).deinit(a);
            expected_reads -= if (self.index == 0) owned else 1;
            reads.store(0, .monotonic);
        }
        if (self.mode == .prefetch or self.mode == .failed_read) {
            if (self.mode == .failed_read and self.index == 1) table.rows = 0;
            var reversed = ids;
            std.mem.reverse(u32, &reversed);
            const specs = [_]engram.Prefetch.Spec{
                .{ .at = 100, .len = ids.len, .ids = &ids },
                .{ .at = 100 + ids.len, .len = ids.len, .ids = &reversed },
                .{ .at = 100 + 2 * ids.len, .len = ids.len, .ids = &ids },
            };
            const pool = try engram.ReadPool.create(a);
            defer pool.destroy();
            const pf = try engram.Prefetch.startSharded(pool, a, &.{&table}, &specs, 1, ids.len, exchange);
            defer pf.finish();
            try t.expect(pf.matches(100, &ids));
            try t.expect(!pf.matches(100, ids[0..1]));
            if (self.mode == .failed_read) {
                try expectError(error.EngramRead, pf.exchangeSharded(100, 0, 0));
                return;
            }
            const first = try pf.exchangeSharded(100, 0, 0);
            defer first.deinit(a);
            try self.expectRows(first);
            try expectError(error.EngramShard, pf.take(100 + ids.len, 0, 0));
            try pf.exchangeChunk(100 + ids.len);
            const second = try pf.take(100 + ids.len, 0, 0);
            defer second.deinit(a);
            const reference = try self.source.read(a, &reversed);
            defer reference.deinit(a);
            try t.expectEqualSlices(u8, reference.w, second.w);
            try t.expectEqualSlices(u8, reference.s, second.s);
            // Leaving the last grid unconsumed exercises cancellation and destruction.
        } else {
            const first = try table.readSharded(a, &ids, exchange);
            defer first.deinit(a);
            try self.expectRows(first);
        }
        try t.expectEqual(expected_reads, reads.load(.monotonic));
        try t.expect(cache.hasAll(&ids));
        const warm_round = self.round;
        const warm_hits = cache.hits;
        const warm = try table.readSharded(a, &ids, exchange);
        defer warm.deinit(a);
        try self.expectRows(warm);
        try t.expectEqual(expected_reads, reads.load(.monotonic));
        try t.expectEqual(@as(u64, ids.len), cache.hits - warm_hits);
        for (self.world.rounds[warm_round..self.round]) |*r| try t.expect(r.lengths[self.index] < 66);
        if (self.mode == .cold) for ([_]usize{ 0, 1, 3 }) |len| {
            const edge = try table.readSharded(a, ids[0..len], exchange);
            defer edge.deinit(a);
            try t.expectEqualSlices(u8, self.want.w[0 .. len * table.w_row], edge.w);
            try t.expectEqualSlices(u8, self.want.s[0 .. len * table.sdim], edge.s);
        };
    }

    fn expectRows(self: *Rank, raw: Table.Raw) !void {
        try t.expectEqualSlices(u8, self.want.w, raw.w);
        try t.expectEqualSlices(u8, self.want.s, raw.s);
    }
};

fn exerciseWorld(size: u32, mode: Case, table: Table, want: Table.Raw) !void {
    var world: World = .{ .size = size };
    var ranks: [max_ranks]Rank = undefined;
    var threads: [max_ranks]std.Thread = undefined;
    {
        var started: usize = 0;
        defer for (threads[0..started]) |thread| thread.join();
        for (0..size) |i| {
            ranks[i] = .{ .world = &world, .index = @intCast(i), .source = table, .mode = mode, .want = want };
            threads[i] = try std.Thread.spawn(.{}, Rank.entry, .{&ranks[i]});
            started += 1;
        }
    }
    for (ranks[0..size]) |rank| if (rank.failure) |err| return err;
}

pub fn run(comptime writeShard: anytype) !void {
    var dir = t.tmpDir(.{});
    defer dir.cleanup();
    try writeShard(t.io, dir.dir, unique);
    var path: [512]u8 = undefined;
    var table = try Table.open(a, path[0..try dir.dir.realPath(t.io, &path)], .{
        .weight = "layers.1.engram.embed.weight",
        .scale = "layers.1.engram.embed.scale",
    }, unique, 64);
    defer table.close();
    const want = try table.read(a, &ids);
    defer want.deinit(a);
    for ([_]u32{ 1, 2, 4 }) |size| try exerciseWorld(size, .cold, table, want);
    try exerciseWorld(4, .asymmetric, table, want);
    try exerciseWorld(2, .prefetch, table, want);
    try exerciseWorld(2, .failed_read, table, want);
    try exerciseWorld(2, .evicted, table, want);
    try exerciseWorld(2, .failed_deferred, table, want);
}

test "engram: TP shard reads, exchange, cache and cancellation" {
    try run(engram.writePatternShard);
}
