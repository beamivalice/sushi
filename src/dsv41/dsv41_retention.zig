const std = @import("std");
const cfg = @import("dsv41_config.zig");
const t = std.testing;

const pool = @import("../tensor/pool_class.zig");

const INITIAL_DECODE_SLACK = 512;

pub fn initialReach(end: usize, prompt: usize) usize {
    return @min(end, prompt +| INITIAL_DECODE_SLACK);
}

pub fn nextReach(end: usize, reach: usize, need: usize) usize {
    if (need <= reach) return reach;
    const step = @max(INITIAL_DECODE_SLACK, reach / 16);
    const stepped = need +| step;
    return if (end != 0) @min(@max(end, need), stepped) else stepped;
}

pub fn reserveRows(rows: anytype, goal: usize, shared: bool, stream: anytype) !void {
    const target = @max(goal, rows.used);
    if (target != rows.cap or shared) try rows.regrow(target, stream);
    rows.goal = goal;
}

pub fn trimTarget(cap: usize, used: usize, codes: usize, scales: usize, shared: bool) ?usize {
    const target = cfg.reservedRows(used);
    if (cap <= target) return if (shared) cap else null;
    if (!shared and pool.poolBytes(cap *| codes) == pool.poolBytes(target *| codes) and
        pool.poolBytes(cap *| scales) == pool.poolBytes(target *| scales)) return null;
    return target;
}

pub fn reusable(enabled: bool, failed: bool, no_store: bool, state: anytype, live: anytype) bool {
    if (!enabled or failed or no_store or state.n == 0 or !live.ready or live.state_id != state.id or live.tokens.len == 0) return false;
    const bound = @min(live.tokens.len, state.n);
    for (live.points.items) |p| if (p.pos <= bound) return true;
    return false;
}

pub fn parkAllowance(enabled: bool, cap: u64, snapshots: u64) u64 {
    if (!enabled) return 0;
    return if (cap == 0) std.math.maxInt(u64) else cap -| snapshots;
}

pub fn compactSlots(slots: anytype, gpa: anytype, nl: usize, nd: usize) void {
    for (slots) |*slot| {
        if (slot.isFree(nl, nd) catch false) slot.deinit(gpa, nl, nd);
    }
}

pub fn fillOwner(owner: anytype, comptime make: anytype, args: anytype) !void {
    if (owner.* == null) owner.* = try @call(.auto, make, args);
}

pub fn removeFollower(map: anytype, rid: u64) ?struct { value: @TypeOf(map.get(rid).?), idle: bool } {
    const removed = map.fetchRemove(rid) orelse return null;
    return .{ .value = removed.value, .idle = map.count() == 0 };
}

test "dsv41 bounded reach grows compressed rows without losing the pending prefix" {
    const Fake = struct {
        used: usize = 0,
        goal: usize = 0,
        cap: usize = 0,
        data: []u8 = &.{},
        pub fn regrow(self: *@This(), n: usize, _: void) !void {
            self.data = try t.allocator.realloc(self.data, n);
            self.cap = n;
        }
    };
    const c = try cfg.parseText(cfg.release_config);
    var rows: Fake = .{};
    defer t.allocator.free(rows.data);
    const end = 1_000_035;
    const first = initialReach(end, 35);
    try t.expectEqual(547, first);
    try t.expectEqual(40, initialReach(40, 35));
    try reserveRows(&rows, c.storeRows(2, first), false, {});
    try t.expectEqual(282, rows.cap);
    rows.used = 547 / 2;
    @memset(rows.data[0..rows.used], 42);
    const next = nextReach(end, first, 548);
    try reserveRows(&rows, c.storeRows(2, next), false, {});
    try t.expect(next > 548 and next < 2048);
    try t.expectEqual(rows.cap, rows.goal);
    try t.expectEqual(rows.cap + 1, cfg.grownRows(rows.cap, rows.cap, 1, rows.goal));
    try t.expect(std.mem.allEqual(u8, rows.data[0..rows.used], 42));
    // Unbound (end == 0) still grows in stepped increments instead of 1 token per decode step.
    try t.expectEqual(1025, nextReach(0, 512, 513));
    try t.expectEqual(1000, nextReach(1000, 512, 513));
    try t.expectEqual(120, nextReach(100, 100, 120));
}

test "dsv41 trim never enlarges or copies equivalent sole planes" {
    try t.expectEqual(null, trimTarget(35, 35, 256, 32, false));
    try t.expectEqual(35, trimTarget(35, 35, 256, 32, true).?);
    try t.expectEqual(null, trimTarget(96, 65, 64, 4, false));
    try t.expectEqual(69, trimTarget(96, 65, 64, 4, true).?);
    try t.expectEqual(69, trimTarget(160, 65, 256, 32, false).?);
}

test "dsv41 single row requires reusable published points and a writable cache" {
    const points = [_]struct { pos: usize }{.{ .pos = 16 }};
    const state = .{ .id = 1, .n = 20 };
    const live = .{ .ready = true, .state_id = 1, .tokens = @as([20]u32, undefined), .points = .{ .items = &points } };
    try t.expect(reusable(true, false, false, state, live));
    try t.expect(!reusable(false, false, false, state, live));
    try t.expect(!reusable(true, true, false, state, live));
    try t.expect(!reusable(true, false, true, state, live));
    try t.expect(!reusable(true, false, false, .{ .id = 2, .n = 20 }, live));
    try t.expect(!reusable(true, false, false, .{ .id = 1, .n = 15 }, live));
    try t.expectEqual(10, parkAllowance(true, 100, 90));
    try t.expectEqual(0, parkAllowance(true, 100, 120));
    try t.expectEqual(std.math.maxInt(u64), parkAllowance(true, 0, 90));
    try t.expectEqual(0, parkAllowance(false, 100, 0));
}

test "dsv41 compactForPark releases unused slots and refills around aliases" {
    const Slot = struct {
        owner: ?usize = 1,
        alias: bool = false,
        pub fn isFree(self: *@This(), _: usize, _: usize) !bool {
            return !self.alias;
        }
        pub fn deinit(self: *@This(), _: void, _: usize, _: usize) void {
            self.owner = null;
        }
    };
    var slots = [_]Slot{ .{}, .{ .alias = true }, .{} };
    compactSlots(&slots, {}, 1, 0);
    try t.expect(slots[0].owner == null and slots[2].owner == null);
    try t.expectEqual(1, slots[1].owner.?);
    for (&slots) |*slot| try fillOwner(&slot.owner, struct {
        fn make() !usize {
            return 2;
        }
    }.make, .{});
    try t.expectEqual(2, slots[0].owner.?);
    try t.expectEqual(1, slots[1].owner.?);
    try t.expectEqual(2, slots[2].owner.?);
}

test "dsv41 follower drains only on last removal" {
    var map: std.AutoHashMapUnmanaged(u64, void) = .empty;
    defer map.deinit(t.allocator);
    try map.put(t.allocator, 1, {});
    try map.put(t.allocator, 2, {});
    try t.expect(!removeFollower(&map, 1).?.idle);
    try t.expect(removeFollower(&map, 1) == null);
    try t.expect(removeFollower(&map, 2).?.idle);
    try t.expect(removeFollower(&map, 2) == null);
}
