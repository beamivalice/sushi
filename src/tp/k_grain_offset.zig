//! Type-enforced 128-element K-grain offset for SplitMix64+FWHT128 activation rotation.
//! Prevents passing raw element indices or silently omitting K-shard rotation offsets on rank > 0.
const std = @import("std");
const expectError = @import("../test_expect.zig").expectError;
const testing = std.testing;

pub const grain_elements: u32 = 128;
pub const max_grains: u32 = std.math.maxInt(u32) >> 7;

pub const KGrainOffset = enum(u32) {
    zero = 0,
    _,

    /// Constructs a `KGrainOffset` from a 128-aligned element offset (debug-checked).
    pub fn fromElements(k_lo: u32) KGrainOffset {
        std.debug.assert(k_lo % grain_elements == 0);
        return @fromBackingInt(@intCast(k_lo / grain_elements));
    }

    /// Checked constructor returning `error.UnalignedKGrain` if `k_lo % 128 != 0`.
    pub fn checkedFromElements(k_lo: u32) error{UnalignedKGrain}!KGrainOffset {
        if (k_lo % grain_elements != 0) return error.UnalignedKGrain;
        return @fromBackingInt(@intCast(k_lo / grain_elements));
    }

    /// Returns the offset in 128-element grains (for Metal `K_OFFSET` function constant).
    pub fn grains(self: KGrainOffset) u32 {
        return @backingInt(self);
    }

    /// Returns the offset in elements (`grains() * 128`).
    pub fn elements(self: KGrainOffset) u64 {
        return @as(u64, @backingInt(self)) * grain_elements;
    }

    /// Returns the validated `i32` grain count for Metal `fc_int` binding,
    /// guaranteeing `(uint(K_OFFSET) << 7)` cannot overflow 32-bit `uint` in Metal.
    pub fn fcInt(self: KGrainOffset) error{ShapeOverflow}!i32 {
        const g = self.grains();
        if (g > max_grains) return error.ShapeOverflow;
        return @intCast(g);
    }

    /// Returns the validated `i32` grain count for Metal `fc_int` binding with a local
    /// `K`-width `local_k`, guaranteeing `uint(col) + (uint(K_OFFSET) << 7)` cannot wrap
    /// 32-bit `uint` for any column index `0 .. local_k - 1`.
    pub fn fcIntForWidth(self: KGrainOffset, local_k: usize) error{ShapeOverflow}!i32 {
        if (local_k == 0) return error.ShapeOverflow;
        const end = std.math.add(u64, self.elements(), local_k) catch return error.ShapeOverflow;
        if (end - 1 > std.math.maxInt(u32)) return error.ShapeOverflow;
        return self.fcInt();
    }

    pub fn isZero(self: KGrainOffset) bool {
        return self == .zero;
    }
};

test "k_grain_offset: validated constructors, grain conversion, and bounds" {
    try testing.expect(KGrainOffset != u32);
    try testing.expect(KGrainOffset.zero.isZero());
    try testing.expectEqual(@as(u32, 0), KGrainOffset.zero.grains());
    try testing.expectEqual(@as(u64, 0), KGrainOffset.zero.elements());
    try testing.expectEqual(@as(i32, 0), try KGrainOffset.zero.fcInt());
    try testing.expectEqual(@as(i32, 0), try KGrainOffset.zero.fcIntForWidth(128));

    const cases = [_]struct { elems: u32, grains: u32 }{
        .{ .elems = 0, .grains = 0 },
        .{ .elems = 768, .grains = 6 },
        .{ .elems = 2048, .grains = 16 },
        .{ .elems = 6144, .grains = 48 },
        .{ .elems = 16896, .grains = 132 },
    };
    for (cases) |c| {
        const a = KGrainOffset.fromElements(c.elems);
        const b = try KGrainOffset.checkedFromElements(c.elems);
        try testing.expectEqual(a, b);
        try testing.expectEqual(c.grains, a.grains());
        try testing.expectEqual(@as(u64, c.elems), a.elements());
        try testing.expectEqual(@as(i32, @intCast(c.grains)), try a.fcInt());
        try testing.expectEqual(@as(i32, @intCast(c.grains)), try a.fcIntForWidth(16896));
        try testing.expectEqual(c.elems == 0, a.isZero());
    }

    for ([_]u32{ 1, 64, 127, 129, 767, 769, 2047, 6145 }) |bad| {
        try expectError(error.UnalignedKGrain, KGrainOffset.checkedFromElements(bad));
    }

    const ok_max: KGrainOffset = @fromBackingInt(@intCast(max_grains));
    try testing.expectEqual(@as(i32, @intCast(max_grains)), try ok_max.fcInt());
    try testing.expectEqual(@as(i32, @intCast(max_grains)), try ok_max.fcIntForWidth(128));
    try expectError(error.ShapeOverflow, ok_max.fcIntForWidth(256));
    try expectError(error.ShapeOverflow, ok_max.fcIntForWidth(0));
    const ok_prev: KGrainOffset = @fromBackingInt(@intCast(max_grains - 1));
    try testing.expectEqual(@as(i32, @intCast(max_grains - 1)), try ok_prev.fcIntForWidth(256));
    try expectError(error.ShapeOverflow, ok_prev.fcIntForWidth(384));
    const too_big: KGrainOffset = @fromBackingInt(@intCast(max_grains + 1));
    try expectError(error.ShapeOverflow, too_big.fcInt());
    try expectError(error.ShapeOverflow, too_big.fcIntForWidth(128));
}
