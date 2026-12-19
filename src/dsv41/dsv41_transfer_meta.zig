//! Shape is implicit in the same-build model, its KV settings and token count.
const std = @import("std");
const ablation = @import("../ablation.zig");
const prefix_policy = @import("../prefix_policy.zig");
const expectError = @import("../test_expect.zig").expectError;
const magic = "DS41KV01";
const magic_v2 = "DS41KV02";
pub const size = magic.len + 1 + 8 + 4 + 8;
pub const span_size: usize = 8 + 8 + 8;
pub const size_v2 = magic_v2.len + 1 + 8 + 4 + 8 + 1 + 4 + 4 + 8;
pub const max_media_spans: usize = 4096;

pub fn encodedHeaderBytes(chain_len: usize) usize {
    if (chain_len == 0) return size_v2;
    return size_v2 +| (chain_len *| span_size);
}

pub fn encode(a: std.mem.Allocator, rows: []const u8, tools: bool, active: ?ablation.Active) ![]u8 {
    return encodeWithMedia(a, rows, tools, active, 0, null, &.{});
}

pub fn encodeWithMedia(
    a: std.mem.Allocator,
    rows: []const u8,
    tools: bool,
    active: ?ablation.Active,
    vision_key: u64,
    media_start: ?u32,
    media_chain: []const prefix_policy.MediaSpan,
) ![]u8 {
    if (vision_key == 0 and media_start == null and media_chain.len == 0) {
        const out = try a.alloc(u8, try std.math.add(usize, size, rows.len));
        @memcpy(out[0..8], magic);
        out[8] = @intFromBool(tools);
        std.mem.writeInt(u64, out[9..17], if (active) |v| v.hash else 0, .little);
        std.mem.writeInt(u32, out[17..21], if (active) |v| @bitCast(v.strength) else 0, .little);
        std.mem.writeInt(u64, out[21..29], rows.len, .little);
        @memcpy(out[size..], rows);
        return out;
    }
    if (media_chain.len > max_media_spans) return error.InvalidEnvelope;
    const chain_len = try std.math.mul(usize, media_chain.len, span_size);
    const hdr_len = try std.math.add(usize, size_v2, chain_len);
    const out = try a.alloc(u8, try std.math.add(usize, hdr_len, rows.len));
    @memcpy(out[0..8], magic_v2);
    out[8] = @intFromBool(tools);
    std.mem.writeInt(u64, out[9..17], if (active) |v| v.hash else 0, .little);
    std.mem.writeInt(u32, out[17..21], if (active) |v| @bitCast(v.strength) else 0, .little);
    std.mem.writeInt(u64, out[21..29], vision_key, .little);
    out[29] = @intFromBool(media_start != null);
    std.mem.writeInt(u32, out[30..34], media_start orelse 0, .little);
    std.mem.writeInt(u32, out[34..38], @intCast(media_chain.len), .little);
    std.mem.writeInt(u64, out[38..46], rows.len, .little);
    var off: usize = size_v2;
    for (media_chain) |span| {
        std.mem.writeInt(u64, out[off..][0..8], span.start, .little);
        std.mem.writeInt(u64, out[off + 8 ..][0..8], span.len, .little);
        std.mem.writeInt(u64, out[off + 16 ..][0..8], span.key, .little);
        off += span_size;
    }
    @memcpy(out[hdr_len..], rows);
    return out;
}

pub const Descriptor = struct {
    rows: []const u8,
    has_tools: bool,
    hash: u64,
    strength: f32,
    vision_key: u64 = 0,
    media_start: ?u32 = null,
    chain_bytes: []const u8 = &.{},

    pub fn active(d: Descriptor, reg: ?*const ablation.Registry, hidden: u32, config_sha: [32]u8) !?ablation.Active {
        if (d.strength == 0) return null;
        const profiles = reg orelse return error.IdentityMismatch;
        const hex = std.fmt.bytesToHex(config_sha, .lower);
        for (profiles.profiles, 0..) |p, i| {
            if (p.hash == d.hash and p.refused == null and p.direction.len == hidden and std.mem.eql(u8, &hex, &p.config_sha256)) return .{ .direction = p.direction, .strength = d.strength, .hash = p.hash, .profile_idx = @intCast(i) };
        }
        return error.IdentityMismatch;
    }

    pub fn decodeMediaChain(d: Descriptor, a: std.mem.Allocator, token_count: usize) ![]prefix_policy.MediaSpan {
        if (d.media_start) |ms| if (ms >= token_count) return error.InvalidEnvelope;
        if (d.chain_bytes.len == 0) return &.{};
        if (d.chain_bytes.len % span_size != 0) return error.InvalidEnvelope;
        const count = d.chain_bytes.len / span_size;
        if (count > max_media_spans) return error.InvalidEnvelope;
        const spans = try a.alloc(prefix_policy.MediaSpan, count);
        errdefer a.free(spans);
        for (spans, 0..) |*span, i| {
            const off = i * span_size;
            const start_u64 = std.mem.readInt(u64, d.chain_bytes[off..][0..8], .little);
            const len_u64 = std.mem.readInt(u64, d.chain_bytes[off + 8 ..][0..8], .little);
            const key = std.mem.readInt(u64, d.chain_bytes[off + 16 ..][0..8], .little);
            const start = std.math.cast(usize, start_u64) orelse return error.InvalidEnvelope;
            const len = std.math.cast(usize, len_u64) orelse return error.InvalidEnvelope;
            if (start >= token_count or len > token_count - start) return error.InvalidEnvelope;
            span.* = .{ .start = start, .len = len, .key = key };
        }
        return spans;
    }
};

fn parseStrengthAndHash(hash: u64, bits: u32) !f32 {
    const strength: f32 = @bitCast(bits);
    if (!(strength >= 0 and strength <= 1) or (strength == 0 and (hash != 0 or bits != 0))) return error.InvalidEnvelope;
    return strength;
}

pub fn decode(b: []const u8) !Descriptor {
    if (b.len > size and std.mem.eql(u8, b[0..8], magic)) {
        if (b[8] > 1 or std.mem.readInt(u64, b[21..29], .little) != b.len - size) return error.InvalidEnvelope;
        const hash = std.mem.readInt(u64, b[9..17], .little);
        const bits = std.mem.readInt(u32, b[17..21], .little);
        const strength = try parseStrengthAndHash(hash, bits);
        return .{ .rows = b[size..], .has_tools = b[8] == 1, .hash = hash, .strength = strength };
    }
    if (b.len > size_v2 and std.mem.eql(u8, b[0..8], magic_v2)) {
        if (b[8] > 1 or b[29] > 1) return error.InvalidEnvelope;
        const hash = std.mem.readInt(u64, b[9..17], .little);
        const bits = std.mem.readInt(u32, b[17..21], .little);
        const strength = try parseStrengthAndHash(hash, bits);
        const vision_key = std.mem.readInt(u64, b[21..29], .little);
        const has_start = b[29] == 1;
        const raw_start = std.mem.readInt(u32, b[30..34], .little);
        if (!has_start and raw_start != 0) return error.InvalidEnvelope;
        const count = std.mem.readInt(u32, b[34..38], .little);
        if (count > max_media_spans) return error.InvalidEnvelope;
        const chain_len = std.math.mul(usize, count, span_size) catch return error.InvalidEnvelope;
        const hdr_len = std.math.add(usize, size_v2, chain_len) catch return error.InvalidEnvelope;
        if (hdr_len >= b.len) return error.InvalidEnvelope;
        const rows_len = std.mem.readInt(u64, b[38..46], .little);
        if (rows_len != b.len - hdr_len) return error.InvalidEnvelope;
        return .{
            .rows = b[hdr_len..],
            .has_tools = b[8] == 1,
            .hash = hash,
            .strength = strength,
            .vision_key = vision_key,
            .media_start = if (has_start) raw_start else null,
            .chain_bytes = b[size_v2..hdr_len],
        };
    }
    return error.InvalidEnvelope;
}

test "DeepSeek snapshot round trip rejects corrupt lengths, flags and strengths" {
    const t = std.testing;
    const raw = try encode(t.allocator, "tensor rows", true, null);
    defer t.allocator.free(raw);
    const view = try decode(raw);
    try t.expectEqualStrings("tensor rows", view.rows);
    try t.expect(view.has_tools);
    try t.expectEqual(@as(u64, 0), view.vision_key);
    try t.expectEqual(@as(?u32, null), view.media_start);
    try t.expectEqual(@as(usize, 0), view.chain_bytes.len);
    try t.expectEqual(null, try view.active(null, 1, @splat(0)));
    for ([_]usize{ 0, 8, 9, 20, 21 }) |offset| {
        raw[offset] ^= 0xff;
        try expectError(error.InvalidEnvelope, decode(raw));
        raw[offset] ^= 0xff;
    }
    try expectError(error.InvalidEnvelope, decode(raw[0 .. raw.len - 1]));
}

test "DeepSeek snapshot v2 round trips media identity and rejects invalid spans" {
    const t = std.testing;
    const chain = [_]prefix_policy.MediaSpan{
        .{ .start = 4, .len = 12, .key = 0x1111_2222_3333_4444 },
        .{ .start = 20, .len = 8, .key = 0xaaaa_bbbb_cccc_dddd },
    };
    const raw = try encodeWithMedia(t.allocator, "kv-rows", true, null, chain[1].key, 4, &chain);
    defer t.allocator.free(raw);
    try t.expectEqualStrings(magic_v2, raw[0..8]);
    const view = try decode(raw);
    try t.expectEqualStrings("kv-rows", view.rows);
    try t.expect(view.has_tools);
    try t.expectEqual(chain[1].key, view.vision_key);
    try t.expectEqual(@as(?u32, 4), view.media_start);
    const decoded_chain = try view.decodeMediaChain(t.allocator, 32);
    defer t.allocator.free(decoded_chain);
    try t.expectEqualSlices(prefix_policy.MediaSpan, &chain, decoded_chain);
    // Reject media_start or span extending past token_count.
    try expectError(error.InvalidEnvelope, view.decodeMediaChain(t.allocator, 4));
    try expectError(error.InvalidEnvelope, view.decodeMediaChain(t.allocator, 27));
    // Reject corrupt v2 flags, non-zero start when absent, and truncated chain.
    raw[29] = 0;
    try expectError(error.InvalidEnvelope, decode(raw));
    raw[29] = 1;
    raw[29] = 2;
    try expectError(error.InvalidEnvelope, decode(raw));
    raw[29] = 1;
    try expectError(error.InvalidEnvelope, decode(raw[0 .. raw.len - 1]));
    try expectError(error.InvalidEnvelope, decode(raw[0..size_v2]));
}

test "import binds the snapshot direction to a usable profile on this pack" {
    const t = std.testing;
    const d: Descriptor = .{ .rows = "kv", .has_tools = false, .hash = 42, .strength = 0.75 };
    var profiles = [_]ablation.Profile{.{ .name = "axis", .direction = &.{ 1, 0 }, .hash = 42 }};
    var reg: ablation.Registry = .{ .arena = .init(t.allocator), .profiles = &profiles, .key_digest = @splat(0) };
    defer reg.arena.deinit();
    const a = (try d.active(&reg, 2, @splat(0))).?;
    try t.expectEqual(d.hash, a.hash);
    try t.expectEqual(d.strength, a.strength);
    try expectError(error.IdentityMismatch, d.active(null, 2, @splat(0)));
    try expectError(error.IdentityMismatch, d.active(&reg, 3, @splat(0)));
    try expectError(error.IdentityMismatch, d.active(&reg, 2, @splat(1)));
    profiles[0].refused = "bad profile";
    try expectError(error.IdentityMismatch, d.active(&reg, 2, @splat(0)));
}
