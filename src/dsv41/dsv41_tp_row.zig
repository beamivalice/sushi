//! Row payloads shared by the DeepSeek TP forward and forward_rows messages.
const std = @import("std");
const abl = @import("../ablation.zig");
const expectError = @import("../test_expect.zig").expectError;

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
    try expectError(error.Dsv41InvalidTpPayload, decode(buf[0 .. a - 1]));
}

/// Each follower needs only the image rows this chunk splices. An exhausted one-row view keeps
/// media present for text-only chunks, so leader and follower select the same forward path.
pub fn mediaSpan(payload: []const u8, elems: usize, dim: usize, elem_bytes: usize, offset: usize, count: usize) !struct { bytes: []const u8, rows: usize, offset: usize } {
    if (dim == 0 or elem_bytes == 0 or elems == 0 or elems % dim != 0 or elems > payload.len / elem_bytes)
        return error.Dsv41InvalidTpPayload;
    const total = elems / dim;
    if (offset >= total or count == 0) return .{ .bytes = payload[0 .. dim * elem_bytes], .rows = 1, .offset = 1 };
    if (count > total - offset) return error.Dsv41VisionRowsShort;
    const stride = dim * elem_bytes;
    return .{ .bytes = payload[offset * stride ..][0 .. count * stride], .rows = count, .offset = 0 };
}

test "TP media slices the current soft-token rows and preserves exhausted chunks" {
    const t = std.testing;
    const wire = "AAAABBBBCCCC";
    const mid = try mediaSpan(wire, 6, 2, 2, 1, 2);
    try t.expectEqualSlices(u8, "BBBBCCCC", mid.bytes);
    try t.expectEqual(@as(usize, 2), mid.rows);
    try t.expectEqual(@as(usize, 0), mid.offset);
    for ([_][2]usize{ .{ 3, 1 }, .{ 1, 0 } }) |rc| {
        const done = try mediaSpan(wire, 6, 2, 2, rc[0], rc[1]);
        try t.expectEqual(done.rows, done.offset);
        try t.expectEqualSlices(u8, "AAAA", done.bytes);
    }
    try expectError(error.Dsv41InvalidTpPayload, mediaSpan(wire[0..11], 6, 2, 2, 0, 1));
    try expectError(error.Dsv41InvalidTpPayload, mediaSpan(wire, 5, 2, 2, 0, 1));
    try expectError(error.Dsv41VisionRowsShort, mediaSpan(wire, 6, 2, 2, 2, 2));
}
