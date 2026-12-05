//! A segment of the TP forward_rows message. Word counts exclude adjacent segments.
const std = @import("std");
const abl = @import("../ablation.zig");

pub const header_words = 6;

pub fn encode(dest: []u32, rid: u64, ids: []const u32, active: ?abl.Active) usize {
    const step = abl.tpStepPayload(active);
    dest[0..header_words].* = .{ @truncate(rid), @truncate(rid >> 32), @intCast(ids.len), step.flags, step.strength_bits, step.profile_idx };
    @memcpy(dest[header_words..][0..ids.len], ids);
    return header_words + ids.len;
}

pub fn decode(src: []const u32) !struct { rid: u64, step: abl.TpStep, ids: []const u32 } {
    if (src.len < header_words or src[2] > src.len - header_words) return error.Dsv41InvalidTpPayload;
    return .{
        .rid = @as(u64, src[0]) | (@as(u64, src[1]) << 32),
        .step = .{ .flags = src[3], .strength_bits = src[4], .profile_idx = src[5] },
        .ids = src[header_words..][0..src[2]],
    };
}

test "forward_rows adapter preserves adjacent plain and ablated segment boundaries" {
    const t = std.testing;
    var buf: [15]u32 = undefined;
    const rid = 0x98765432abcdef01;
    const active: abl.Active = .{ .hash = 9, .profile_idx = 3, .strength = 0.75, .direction = &.{1} };
    const a = encode(&buf, rid, &.{ 2, 4 }, active);
    const b = encode(buf[a..], 7, &.{42}, null);
    try t.expectEqual(buf.len, a + b);
    const row = try decode(&buf);
    try t.expectEqual(@as(u64, rid), row.rid);
    try t.expectEqualSlices(u32, &.{ 2, 4 }, row.ids);
    try t.expectEqual(abl.tpStepPayload(active), row.step);
    const next = try decode(buf[header_words + row.ids.len ..]);
    try t.expectEqual(abl.TpStep{}, next.step);
    try t.expectEqualSlices(u32, &.{42}, next.ids);
    try t.expectError(error.Dsv41InvalidTpPayload, decode(buf[0 .. a - 1]));
}
