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

pub const CoveredMedia = struct {
    vision_key: u64 = 0,
    media_start: ?u32 = null,
    chain_len: usize = 0,
    last_span_len: usize = 0,
};

/// Projects a live record's media metadata onto the `token_count` tokens actually exported:
/// drops tail spans past `token_count` (e.g. after rollback or partial publish), clamps any
/// straddling final span to `token_count - span.start`, and collapses to text-only when no
/// media falls inside `0..token_count`.
pub fn coveredMedia(
    vision_key: u64,
    media_start: ?u32,
    media_chain: []const prefix_policy.MediaSpan,
    token_count: usize,
) CoveredMedia {
    const ms_usize: ?usize = if (media_start) |v| @as(usize, v) else null;
    const stamped = prefix_policy.truncatedMediaKey(media_chain, vision_key, ms_usize, token_count);
    if (stamped.key == 0) return .{};
    if (stamped.start == null or media_chain.len == 0) {
        return .{ .vision_key = stamped.key, .media_start = stamped.start };
    }
    var n: usize = 0;
    for (media_chain) |span| {
        if (span.start >= token_count) break;
        n += 1;
    }
    if (n == 0) return .{ .vision_key = stamped.key, .media_start = stamped.start };
    const last = media_chain[n - 1];
    return .{
        .vision_key = stamped.key,
        .media_start = stamped.start,
        .chain_len = n,
        .last_span_len = @min(last.len, token_count - last.start),
    };
}

pub fn encode(a: std.mem.Allocator, rows: []const u8, tools: bool, active: ?ablation.Active) ![]u8 {
    return encodeWithMedia(a, rows, tools, active, 0, null, &.{});
}

pub fn encodeCoveredMedia(
    a: std.mem.Allocator,
    rows: []const u8,
    tools: bool,
    active: ?ablation.Active,
    vision_key: u64,
    media_start: ?u32,
    media_chain: []const prefix_policy.MediaSpan,
    token_count: usize,
) ![]u8 {
    const cov = coveredMedia(vision_key, media_start, media_chain, token_count);
    return encodeWithMediaInner(
        a,
        rows,
        tools,
        active,
        cov.vision_key,
        cov.media_start,
        media_chain[0..cov.chain_len],
        if (cov.chain_len > 0) cov.last_span_len else null,
    );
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
    return encodeWithMediaInner(a, rows, tools, active, vision_key, media_start, media_chain, null);
}

fn encodeWithMediaInner(
    a: std.mem.Allocator,
    rows: []const u8,
    tools: bool,
    active: ?ablation.Active,
    vision_key: u64,
    media_start: ?u32,
    media_chain: []const prefix_policy.MediaSpan,
    last_span_len: ?usize,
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
    if (vision_key == 0 or media_chain.len > max_media_spans) return error.InvalidEnvelope;
    if (media_chain.len > 0) {
        const ms = media_start orelse return error.InvalidEnvelope;
        var prev_start: usize = 0;
        var prev_end: usize = 0;
        for (media_chain, 0..) |span, i| {
            if (span.key == 0) return error.InvalidEnvelope;
            const span_len = if (i + 1 == media_chain.len) (last_span_len orelse span.len) else span.len;
            const end = std.math.add(usize, span.start, span_len) catch return error.InvalidEnvelope;
            if (i == 0) {
                if (span.start != ms) return error.InvalidEnvelope;
            } else if (span.start <= prev_start or span.start < prev_end) {
                return error.InvalidEnvelope;
            }
            prev_start = span.start;
            prev_end = end;
        }
        if (media_chain[media_chain.len - 1].key != vision_key) return error.InvalidEnvelope;
    }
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
    for (media_chain, 0..) |span, i| {
        const span_len = if (i + 1 == media_chain.len) (last_span_len orelse span.len) else span.len;
        std.mem.writeInt(u64, out[off..][0..8], span.start, .little);
        std.mem.writeInt(u64, out[off + 8 ..][0..8], span_len, .little);
        std.mem.writeInt(u64, out[off + 16 ..][0..8], span.key, .little);
        off += span_size;
    }
    @memcpy(out[hdr_len..], rows);
    return out;
}

fn validateChainBytes(
    chain_bytes: []const u8,
    vision_key: u64,
    media_start: ?u32,
    token_count: ?usize,
    out: ?[]prefix_policy.MediaSpan,
) !void {
    if (vision_key == 0) {
        if (media_start != null or chain_bytes.len != 0) return error.InvalidEnvelope;
        return;
    }
    if (token_count) |tc| {
        if (media_start) |ms| if (ms >= tc) return error.InvalidEnvelope;
    }
    if (chain_bytes.len == 0) return;
    const ms = media_start orelse return error.InvalidEnvelope;
    if (chain_bytes.len % span_size != 0) return error.InvalidEnvelope;
    const count = chain_bytes.len / span_size;
    if (count > max_media_spans) return error.InvalidEnvelope;
    var prev_start: u64 = 0;
    var prev_end: u64 = 0;
    var last_key: u64 = 0;
    for (0..count) |i| {
        const off = i * span_size;
        const start_u64 = std.mem.readInt(u64, chain_bytes[off..][0..8], .little);
        const len_u64 = std.mem.readInt(u64, chain_bytes[off + 8 ..][0..8], .little);
        const key = std.mem.readInt(u64, chain_bytes[off + 16 ..][0..8], .little);
        if (key == 0) return error.InvalidEnvelope;
        const end_u64 = std.math.add(u64, start_u64, len_u64) catch return error.InvalidEnvelope;
        if (i == 0) {
            if (start_u64 != ms) return error.InvalidEnvelope;
        } else if (start_u64 <= prev_start or start_u64 < prev_end) {
            return error.InvalidEnvelope;
        }
        if (token_count) |tc| {
            const start = std.math.cast(usize, start_u64) orelse return error.InvalidEnvelope;
            const len = std.math.cast(usize, len_u64) orelse return error.InvalidEnvelope;
            if (start >= tc or len > tc - start) return error.InvalidEnvelope;
            if (out) |spans| spans[i] = .{ .start = start, .len = len, .key = key };
        }
        prev_start = start_u64;
        prev_end = end_u64;
        last_key = key;
    }
    if (last_key != vision_key) return error.InvalidEnvelope;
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
        if (d.chain_bytes.len == 0) {
            try validateChainBytes(d.chain_bytes, d.vision_key, d.media_start, token_count, null);
            return &.{};
        }
        if (d.chain_bytes.len % span_size != 0) return error.InvalidEnvelope;
        const count = d.chain_bytes.len / span_size;
        if (count > max_media_spans) return error.InvalidEnvelope;
        const spans = try a.alloc(prefix_policy.MediaSpan, count);
        errdefer a.free(spans);
        try validateChainBytes(d.chain_bytes, d.vision_key, d.media_start, token_count, spans);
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
        const media_start: ?u32 = if (has_start) raw_start else null;
        const chain_bytes = b[size_v2..hdr_len];
        try validateChainBytes(chain_bytes, vision_key, media_start, null, null);
        return .{
            .rows = b[hdr_len..],
            .has_tools = b[8] == 1,
            .hash = hash,
            .strength = strength,
            .vision_key = vision_key,
            .media_start = media_start,
            .chain_bytes = chain_bytes,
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
    // Single-key media with and without media_start (no chain) round-trip cleanly.
    for ([_]?u32{ 4, null }) |ms| {
        const single = try encodeWithMedia(t.allocator, "kv-rows", false, null, chain[0].key, ms, &.{});
        defer t.allocator.free(single);
        try t.expectEqualStrings(magic_v2, single[0..8]);
        const sv = try decode(single);
        try t.expectEqual(chain[0].key, sv.vision_key);
        try t.expectEqual(ms, sv.media_start);
        const sc = try sv.decodeMediaChain(t.allocator, 16);
        try t.expectEqual(@as(usize, 0), sc.len);
        if (ms != null) try expectError(error.InvalidEnvelope, sv.decodeMediaChain(t.allocator, 4));
    }
    // Reject media_start or span extending past token_count.
    try expectError(error.InvalidEnvelope, view.decodeMediaChain(t.allocator, 4));
    try expectError(error.InvalidEnvelope, view.decodeMediaChain(t.allocator, 27));
    // Reject corrupt v2 flags, non-zero start when absent, and truncated chain.
    raw[29] = 0;
    try expectError(error.InvalidEnvelope, decode(raw));
    raw[29] = 2;
    try expectError(error.InvalidEnvelope, decode(raw));
    raw[29] = 1;
    raw[8] = 2;
    try expectError(error.InvalidEnvelope, decode(raw));
    raw[8] = 1;
    try expectError(error.InvalidEnvelope, decode(raw[0 .. raw.len - 1]));
    try expectError(error.InvalidEnvelope, decode(raw[0..size_v2]));
}

test "DeepSeek snapshot v2 rejects inconsistent media identity and malformed chains" {
    const t = std.testing;
    const k1: u64 = 0x1111_2222_3333_4444;
    const k2: u64 = 0xaaaa_bbbb_cccc_dddd;
    const chain = [_]prefix_policy.MediaSpan{
        .{ .start = 4, .len = 12, .key = k1 },
        .{ .start = 20, .len = 8, .key = k2 },
    };

    // Encode-side rejections for inconsistent media identity and malformed chains.
    try expectError(error.InvalidEnvelope, encodeWithMedia(t.allocator, "kv", false, null, 0, 4, &.{}));
    try expectError(error.InvalidEnvelope, encodeWithMedia(t.allocator, "kv", false, null, 0, null, &chain));
    try expectError(error.InvalidEnvelope, encodeWithMedia(t.allocator, "kv", false, null, k2, null, &chain));
    try expectError(error.InvalidEnvelope, encodeWithMedia(t.allocator, "kv", false, null, k1, 4, &chain));
    try expectError(error.InvalidEnvelope, encodeWithMedia(t.allocator, "kv", false, null, k2, 5, &chain));
    try expectError(error.InvalidEnvelope, encodeWithMedia(t.allocator, "kv", false, null, k2, 3, &chain));
    try expectError(error.InvalidEnvelope, encodeWithMedia(t.allocator, "kv", false, null, k2, 20, &.{
        .{ .start = 20, .len = 4, .key = k1 },
        .{ .start = 4, .len = 4, .key = k2 },
    }));
    try expectError(error.InvalidEnvelope, encodeWithMedia(t.allocator, "kv", false, null, k2, 4, &.{
        .{ .start = 4, .len = 10, .key = k1 },
        .{ .start = 13, .len = 4, .key = k2 },
    }));
    try expectError(error.InvalidEnvelope, encodeWithMedia(t.allocator, "kv", false, null, k2, 4, &.{
        .{ .start = 4, .len = 0, .key = k1 },
        .{ .start = 4, .len = 0, .key = k2 },
    }));
    try expectError(error.InvalidEnvelope, encodeWithMedia(t.allocator, "kv", false, null, k2, 4, &.{
        .{ .start = 4, .len = 4, .key = 0 },
        .{ .start = 10, .len = 4, .key = k2 },
    }));

    // Wire-level corruption rejections on decode (valid framing/lengths, bad media invariants).
    const raw = try encodeWithMedia(t.allocator, "kv-rows", true, null, k2, 4, &chain);
    defer t.allocator.free(raw);

    // 1. Mismatched header vision_key vs chain tail key.
    {
        const bad = try t.allocator.dupe(u8, raw);
        defer t.allocator.free(bad);
        std.mem.writeInt(u64, bad[21..29], k1, .little);
        try expectError(error.InvalidEnvelope, decode(bad));
    }
    // 2. Zero vision_key with non-empty chain / media_start.
    {
        const bad = try t.allocator.dupe(u8, raw);
        defer t.allocator.free(bad);
        std.mem.writeInt(u64, bad[21..29], 0, .little);
        try expectError(error.InvalidEnvelope, decode(bad));
    }
    // 3. Non-empty chain with media_start absent (has_start = 0, raw_start = 0).
    {
        const bad = try t.allocator.dupe(u8, raw);
        defer t.allocator.free(bad);
        bad[29] = 0;
        std.mem.writeInt(u32, bad[30..34], 0, .little);
        try expectError(error.InvalidEnvelope, decode(bad));
    }
    // 4. media_start > spans[0].start (would expose image 0 rows to text-only prompts) and < spans[0].start.
    for ([_]u32{ 3, 5 }) |bad_start| {
        const bad = try t.allocator.dupe(u8, raw);
        defer t.allocator.free(bad);
        std.mem.writeInt(u32, bad[30..34], bad_start, .little);
        try expectError(error.InvalidEnvelope, decode(bad));
    }
    // 5. Unsorted spans on the wire.
    {
        const bad = try t.allocator.dupe(u8, raw);
        defer t.allocator.free(bad);
        std.mem.writeInt(u32, bad[30..34], 20, .little);
        std.mem.writeInt(u64, bad[size_v2..][0..8], 20, .little);
        std.mem.writeInt(u64, bad[size_v2 + span_size ..][0..8], 4, .little);
        try expectError(error.InvalidEnvelope, decode(bad));
    }
    // 6. Overlapping spans on the wire (span 0 ends at 16, span 1 starts at 15).
    {
        const bad = try t.allocator.dupe(u8, raw);
        defer t.allocator.free(bad);
        std.mem.writeInt(u64, bad[size_v2 + span_size ..][0..8], 15, .little);
        try expectError(error.InvalidEnvelope, decode(bad));
    }
    // 7. Zero key inside chain on the wire.
    {
        const bad = try t.allocator.dupe(u8, raw);
        defer t.allocator.free(bad);
        std.mem.writeInt(u64, bad[size_v2 + 16 ..][0..8], 0, .little);
        try expectError(error.InvalidEnvelope, decode(bad));
    }
    // 8. start + len u64 overflow in span on the wire.
    {
        const bad = try t.allocator.dupe(u8, raw);
        defer t.allocator.free(bad);
        std.mem.writeInt(u64, bad[size_v2 + 8 ..][0..8], std.math.maxInt(u64), .little);
        try expectError(error.InvalidEnvelope, decode(bad));
    }
    // 9. Zero vision_key with non-null media_start and empty chain.
    {
        const single = try encodeWithMedia(t.allocator, "kv-rows", false, null, k1, 4, &.{});
        defer t.allocator.free(single);
        std.mem.writeInt(u64, single[21..29], 0, .little);
        try expectError(error.InvalidEnvelope, decode(single));
    }
    // 10. Direct Descriptor.decodeMediaChain rejects bad manually-constructed descriptors without leaking.
    {
        const view = try decode(raw);
        var mismatched = view;
        mismatched.vision_key = k1;
        try expectError(error.InvalidEnvelope, mismatched.decodeMediaChain(t.allocator, 32));
        var shifted = view;
        shifted.media_start = 5;
        try expectError(error.InvalidEnvelope, shifted.decodeMediaChain(t.allocator, 32));
        const bogus_empty: Descriptor = .{ .rows = "kv", .has_tools = false, .hash = 0, .strength = 0, .vision_key = 0, .media_start = 4 };
        try expectError(error.InvalidEnvelope, bogus_empty.decodeMediaChain(t.allocator, 32));
    }
}

test "DeepSeek snapshot coveredMedia truncates post-rollback tail spans, clamps straddling spans, and emits v1 before first image" {
    const t = std.testing;
    const k1: u64 = 0x1111_2222_3333_4444;
    const k2: u64 = 0xaaaa_bbbb_cccc_dddd;
    const full_chain = [_]prefix_policy.MediaSpan{
        .{ .start = 4, .len = 12, .key = k1 },
        .{ .start = 20, .len = 8, .key = k2 },
    };

    // 1. Rolled back between image 1 and image 2 (st.n = 18; live.media_chain still carries image 2).
    {
        const raw = try encodeCoveredMedia(t.allocator, "kv-rows", true, null, k1, 4, &full_chain, 18);
        defer t.allocator.free(raw);
        try t.expectEqualStrings(magic_v2, raw[0..8]);
        const view = try decode(raw);
        try t.expectEqual(k1, view.vision_key);
        try t.expectEqual(@as(?u32, 4), view.media_start);
        const spans = try view.decodeMediaChain(t.allocator, 18);
        defer t.allocator.free(spans);
        try t.expectEqualSlices(prefix_policy.MediaSpan, full_chain[0..1], spans);
    }
    // 2. Rolled back at exact start of image 2 (st.n = 20): image 2 not covered.
    {
        const raw = try encodeCoveredMedia(t.allocator, "kv-rows", false, null, k2, 4, &full_chain, 20);
        defer t.allocator.free(raw);
        const view = try decode(raw);
        try t.expectEqual(k1, view.vision_key);
        const spans = try view.decodeMediaChain(t.allocator, 20);
        defer t.allocator.free(spans);
        try t.expectEqualSlices(prefix_policy.MediaSpan, full_chain[0..1], spans);
    }
    // 3. Straddling final image (st.n = 24 cuts [20..28) to len = 4): decodes cleanly at token_count = 24.
    {
        const raw = try encodeCoveredMedia(t.allocator, "kv-rows", false, null, k2, 4, &full_chain, 24);
        defer t.allocator.free(raw);
        const view = try decode(raw);
        try t.expectEqual(k2, view.vision_key);
        const spans = try view.decodeMediaChain(t.allocator, 24);
        defer t.allocator.free(spans);
        try t.expectEqualSlices(prefix_policy.MediaSpan, &.{
            .{ .start = 4, .len = 12, .key = k1 },
            .{ .start = 20, .len = 4, .key = k2 },
        }, spans);
    }
    // 4. Rolled back before image 1 (st.n = 4 or 2, with stale media_chain): collapses cleanly to DS41KV01.
    for ([_]usize{ 2, 4 }) |tc| {
        const raw = try encodeCoveredMedia(t.allocator, "kv-rows", false, null, 0, null, &full_chain, tc);
        defer t.allocator.free(raw);
        try t.expectEqualStrings(magic, raw[0..8]);
        const view = try decode(raw);
        try t.expectEqual(@as(u64, 0), view.vision_key);
        try t.expectEqual(@as(?u32, null), view.media_start);
        const spans = try view.decodeMediaChain(t.allocator, tc);
        try t.expectEqual(@as(usize, 0), spans.len);
    }
    // 5. Legacy len == 0 spans preserve len == 0 across truncation.
    {
        const legacy = [_]prefix_policy.MediaSpan{
            .{ .start = 4, .len = 0, .key = k1 },
            .{ .start = 20, .len = 0, .key = k2 },
        };
        const raw = try encodeCoveredMedia(t.allocator, "kv-rows", false, null, k1, 4, &legacy, 18);
        defer t.allocator.free(raw);
        const view = try decode(raw);
        const spans = try view.decodeMediaChain(t.allocator, 18);
        defer t.allocator.free(spans);
        try t.expectEqualSlices(prefix_policy.MediaSpan, legacy[0..1], spans);
    }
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

test "Sushi peer snapshot round trip preserves model, tokens and KV rows and rejects corruption" {
    const t = std.testing;
    const transfer = @import("../cache_transfer.zig");
    const kv = [_]u8{ 0xff, 0, 0x33, 0x57, 0x20 };
    const tokens = [_]u32{ 19, 0xf312 };
    const id: transfer.Identity = .{ .pack_identity = @splat(9), .settings_key = @splat(16) };
    const payload = try encode(t.allocator, &kv, true, null);
    defer t.allocator.free(payload);
    const wire = try transfer.encode(t.allocator, id, &tokens, payload);
    defer t.allocator.free(wire);
    const imported = try transfer.decode(wire, id);
    try t.expectEqual(tokens.len * 4, imported.token_bytes.len);
    for (tokens, 0..) |token, i| try t.expectEqual(token, imported.token(i));
    const decoded = try decode(imported.payload);
    try t.expectEqualSlices(u8, &kv, decoded.rows);
    try t.expect(decoded.has_tools);
    wire[wire.len - 33] ^= 1;
    try expectError(error.BadChecksum, transfer.decode(wire, id));
}
