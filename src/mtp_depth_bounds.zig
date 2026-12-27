//! `--mtp-min-depth` / `--mtp-max-depth` / `--mtp-lookup-max-depth`: the range every MTP draft-depth decision stays inside.
//! Re-exports canonical types and pure helpers from `src/spec/types.zig` alongside the process-wide `active` bounds.
const std = @import("std");
const runtime_cells = @import("runtime_cells.zig");
const spec_types = @import("spec/types.zig");
const expectError = @import("test_expect.zig").expectError;

pub const default_max_depth = spec_types.default_max_depth;
pub const Bounds = runtime_cells.MtpDepthBounds;

/// Default draft depth (tokens drafted per round).
pub const DEFAULT_DEPTH: u32 = 3;
pub const MAX_DEPTH: u32 = default_max_depth;

/// Group size every coarse head is packed at.
pub const RERANK_COARSE_GROUP: u32 = 64;

pub fn rerankCoarseBits() u32 {
    const p = std.c.getenv("SUSHI_MTP_DRAFT_HEAD_BITS");
    return draftHeadBitsFrom(if (p) |v| std.mem.span(v) else null, 3);
}

/// SUSHI_MTP_DRAFT_HEAD_BITS as read against a head family's unset default.
pub fn draftHeadBitsFrom(raw: ?[]const u8, default: u32) u32 {
    const v = std.fmt.parseInt(u32, raw orelse return default, 10) catch return 0;
    return switch (v) {
        2, 3, 4, 6, 8 => v,
        else => 0,
    };
}

/// Process-wide, set once from the launch flags before a model loads.
pub const SharedState = runtime_cells.MtpDepthBoundsState;
pub const state_cell = runtime_cells.mtp_depth_bounds_state_cell;
pub inline fn shared() *SharedState {
    return state_cell.get();
}

pub const parseDepth = spec_types.parseDepth;
pub const validate = spec_types.validateBounds;
pub const liftCap = spec_types.liftCap;
pub const floorFor = spec_types.floorFor;
pub const clampWidth = spec_types.clampWidth;
pub const plannerWidth = spec_types.plannerWidth;
pub const lookupCap = spec_types.lookupCap;

test "mtp depth bounds: parseDepth takes 1..max_depth and nothing else" {
    try std.testing.expectEqual(@as(u32, 1), try parseDepth("1", 8));
    try std.testing.expectEqual(@as(u32, 8), try parseDepth("8", 8));
    try expectError(error.NotADepth, parseDepth("0", 8));
    try expectError(error.NotADepth, parseDepth("9", 8));
    try expectError(error.NotADepth, parseDepth("-1", 8));
    try expectError(error.NotADepth, parseDepth("+2", 8));
    try expectError(error.NotADepth, parseDepth("0_2", 8));
    try expectError(error.NotADepth, parseDepth("three", 8));
}

test "mtp depth bounds: min above an explicit max or lookup_max is refused, min alone is not" {
    try validate(.{ .min = 2, .max = 7 });
    try validate(.{ .min = 4, .max = 4 });
    try validate(.{ .min = 7, .max = 0 });
    try validate(.{ .min = 2, .max = 2, .lookup_max = 7 });
    try validate(.{ .min = 2, .lookup_max = 2 });
    try expectError(error.MinAboveMax, validate(.{ .min = 5, .max = 4 }));
    try expectError(error.MinAboveLookupMax, validate(.{ .min = 4, .lookup_max = 2 }));
    try expectError(error.MinAboveLookupMax, validate(.{ .min = 4, .max = 6, .lookup_max = 2 }));
}

test "mtp depth bounds: only equal explicit flags pin a depth" {
    try std.testing.expectEqual(@as(?u32, 3), (Bounds{ .min = 3, .max = 3 }).pinned());
    try std.testing.expectEqual(@as(?u32, 2), (Bounds{ .min = 2, .max = 2, .lookup_max = 7 }).pinned());
    try std.testing.expectEqual(@as(?u32, null), (Bounds{ .min = 2, .max = 7 }).pinned());
    try std.testing.expectEqual(@as(?u32, null), (Bounds{ .min = 3, .max = 0 }).pinned());
    try std.testing.expectEqual(@as(?u32, null), (Bounds{ .lookup_max = 7 }).pinned());
    try std.testing.expectEqual(@as(?u32, null), (Bounds{}).pinned());
    try std.testing.expect(!(Bounds{}).explicit());
    try std.testing.expect(!(Bounds{ .lookup_max = 7 }).explicit());
    try std.testing.expect((Bounds{ .min = 2 }).explicit());
    try std.testing.expect((Bounds{ .max = 5 }).explicit());
}

test "mtp depth bounds: a pinned depth is not adaptive" {
    try std.testing.expect((Bounds{}).adaptive(true));
    try std.testing.expect((Bounds{ .min = 2, .max = 4 }).adaptive(true));
    try std.testing.expect(!(Bounds{ .min = 3, .max = 3 }).adaptive(true));
    try std.testing.expect(!(Bounds{}).adaptive(false));
}

test "mtp depth bounds: a floor above the planner's own cap lifts it, the default changes nothing" {
    try std.testing.expectEqual(@as(u32, 6), liftCap(6, .{}, 8));
    try std.testing.expectEqual(@as(u32, 7), liftCap(6, .{ .min = 7 }, 8));
    try std.testing.expectEqual(@as(u32, 6), liftCap(6, .{ .min = 2 }, 8));
    try std.testing.expectEqual(@as(u32, 8), liftCap(6, .{ .min = 9 }, 8));
}

test "mtp depth bounds: a head count below the floor wins over the floor" {
    try std.testing.expectEqual(@as(u32, 3), floorFor(.{ .min = 5 }, 3));
    try std.testing.expectEqual(@as(u32, 2), floorFor(.{ .min = 2 }, 6));
    try std.testing.expectEqual(@as(u32, 1), floorFor(.{}, 6));
}

test "mtp depth bounds: clampWidth holds a width inside lo..hi" {
    try std.testing.expectEqual(@as(u32, 2), clampWidth(1, 2, 7));
    try std.testing.expectEqual(@as(u32, 7), clampWidth(8, 2, 7));
    try std.testing.expectEqual(@as(u32, 5), clampWidth(5, 2, 7));
    try std.testing.expectEqual(@as(u32, 3), clampWidth(6, 5, 3));
}

test "mtp depth bounds: the grouped planner's widths stay in range, a plain tick stays plain, a pin reaches every row" {
    const b = Bounds{ .min = 2, .max = 7 };
    try std.testing.expectEqual(@as(u32, 2), plannerWidth(1, 7, b));
    try std.testing.expectEqual(@as(u32, 4), plannerWidth(4, 7, b));
    try std.testing.expectEqual(@as(u32, 5), plannerWidth(9, 5, b));
    try std.testing.expectEqual(@as(u32, 0), plannerWidth(0, 7, b));
    try std.testing.expectEqual(@as(u32, 1), plannerWidth(1, 7, .{}));
    const pin = Bounds{ .min = 4, .max = 4 };
    try std.testing.expectEqual(@as(u32, 4), plannerWidth(0, 6, pin));
    try std.testing.expectEqual(@as(u32, 4), plannerWidth(2, 6, pin));
    try std.testing.expectEqual(@as(u32, 3), plannerWidth(2, 3, pin));
    try std.testing.expectEqual(@as(u32, 0), plannerWidth(0, 0, pin));
}

test "mtp depth bounds: a lookup draft is held to lookup_max when set, else explicit max" {
    try std.testing.expectEqual(@as(u32, 8), lookupCap(8, .{}));
    try std.testing.expectEqual(@as(u32, 8), lookupCap(8, .{ .min = 3 }));
    try std.testing.expectEqual(@as(u32, 4), lookupCap(8, .{ .max = 4 }));
    try std.testing.expectEqual(@as(u32, 7), lookupCap(7, .{ .max = 8 }));
    try std.testing.expectEqual(@as(u32, 7), lookupCap(7, .{ .max = 2, .lookup_max = 7 }));
    try std.testing.expectEqual(@as(u32, 7), lookupCap(7, .{ .max = 2, .lookup_max = 8 }));
    try std.testing.expectEqual(@as(u32, 5), lookupCap(7, .{ .max = 2, .lookup_max = 5 }));
    try std.testing.expectEqual(@as(u32, 3), lookupCap(8, .{ .max = 6, .lookup_max = 3 }));
    try std.testing.expectEqual(@as(u32, 5), lookupCap(8, .{ .lookup_max = 5 }));
}
