//! RIFF/WEBP container and VP8X extended-header parser (RFC 9649 §2).
//! Zero mutable globals; `getInfo` performs zero heap allocations.
const std = @import("std");
const limits = @import("limits.zig");
const vp8l = @import("vp8l.zig");

pub const Container = struct {
    info: limits.ImageInfo,
    vp8_chunk: ?[]const u8 = null,
    vp8l_chunk: ?[]const u8 = null,
    alph_chunk: ?[]const u8 = null,
    anim_bg_bgra: u32 = 0,
    first_anmf: ?[]const u8 = null,
};

fn parseVp8KeyHeader(payload: []const u8) limits.Error!limits.Dims {
    if (payload.len < 10) return error.Truncated;
    // Bit 0: 0 = keyframe, 1 = interframe (unsupported in WebP).
    if ((payload[0] & 1) != 0) return error.UnsupportedFormat;
    // Bits 1..3: version / profile (0..3).
    const version = (payload[0] >> 1) & 7;
    if (version > 3) return error.InvalidHeader;
    // Keyframe start code 0x9d 0x01 0x2a.
    if (payload[3] != 0x9d or payload[4] != 0x01 or payload[5] != 0x2a) {
        return error.InvalidHeader;
    }
    const width: u32 = limits.readU16LE(payload[6..8]) & 0x3fff;
    const height: u32 = limits.readU16LE(payload[8..10]) & 0x3fff;
    if (width == 0 or height == 0) return error.InvalidHeader;
    return .{ .width = width, .height = height };
}

fn validateRiffHeader(data: []const u8) limits.Error!usize {
    if (data.len < 12) return error.Truncated;
    if (!std.mem.eql(u8, data[0..4], "RIFF")) return error.InvalidHeader;
    const riff_size = limits.readU32LE(data[4..8]);
    if (riff_size < 4) return error.InvalidHeader;
    if (!std.mem.eql(u8, data[8..12], "WEBP")) return error.InvalidHeader;

    const declared_end = std.math.add(usize, 8, @as(usize, riff_size)) catch data.len;
    return @min(data.len, declared_end);
}

/// Parses header dimensions and format flags with zero heap allocations.
/// Does NOT reject oversized VP8X dimensions (up to 24-bit `16,777,216`) so callers
/// can inspect and distinguish `.too_large` from `.unreadable` on header-only buffers.
pub fn getInfo(data: []const u8) limits.Error!limits.ImageInfo {
    const end = try validateRiffHeader(data);
    if (end - 12 < 8) return error.Truncated;

    const fourcc = data[12..16];
    const chunk_size: usize = limits.readU32LE(data[16..20]);
    const avail: usize = end - 20;
    const payload = data[20 .. 20 + @min(chunk_size, avail)];

    if (std.mem.eql(u8, fourcc, "VP8 ")) {
        if (chunk_size < 10) return error.InvalidHeader;
        const dims = try parseVp8KeyHeader(payload);
        return .{
            .width = dims.width,
            .height = dims.height,
            .has_alpha = false,
            .is_animated = false,
            .format = .vp8,
        };
    }

    if (std.mem.eql(u8, fourcc, "VP8L")) {
        if (chunk_size < 5) return error.InvalidHeader;
        const hdr = try vp8l.parseHeader(payload);
        return .{
            .width = hdr.width,
            .height = hdr.height,
            .has_alpha = hdr.has_alpha,
            .is_animated = false,
            .format = .vp8l,
        };
    }

    if (std.mem.eql(u8, fourcc, "VP8X")) {
        if (chunk_size < 10) return error.InvalidHeader;
        if (payload.len < 10) return error.Truncated;
        const flags = payload[0];
        const width: u32 = limits.readU24LE(payload[4..7]) + 1;
        const height: u32 = limits.readU24LE(payload[7..10]) + 1;
        return .{
            .width = width,
            .height = height,
            .has_alpha = (flags & 0x10) != 0,
            .is_animated = (flags & 0x02) != 0,
            .format = .vp8x,
        };
    }

    return error.InvalidHeader;
}

/// Parses the RIFF/WEBP container, handling odd-size chunk padding, skipping metadata
/// chunks (`ICCP`, `EXIF`, `XMP `, unknown), and extracting `ALPH`, `VP8 `, `VP8L`,
/// `ANIM`, and the first `ANMF` chunk.
pub fn parseContainer(data: []const u8) limits.Error!Container {
    const end = try validateRiffHeader(data);
    if (end - 12 < 8) return error.Truncated;

    const first_fourcc = data[12..16];
    const first_size: usize = limits.readU32LE(data[16..20]);
    if (first_size > end - 20) return error.Truncated;
    const first_payload = data[20 .. 20 + first_size];

    if (std.mem.eql(u8, first_fourcc, "VP8 ")) {
        const dims = try parseVp8KeyHeader(first_payload);
        return .{
            .info = .{
                .width = dims.width,
                .height = dims.height,
                .has_alpha = false,
                .is_animated = false,
                .format = .vp8,
            },
            .vp8_chunk = first_payload,
        };
    }

    if (std.mem.eql(u8, first_fourcc, "VP8L")) {
        const hdr = try vp8l.parseHeader(first_payload);
        return .{
            .info = .{
                .width = hdr.width,
                .height = hdr.height,
                .has_alpha = hdr.has_alpha,
                .is_animated = false,
                .format = .vp8l,
            },
            .vp8l_chunk = first_payload,
        };
    }

    if (!std.mem.eql(u8, first_fourcc, "VP8X")) {
        return error.InvalidHeader;
    }

    if (first_size < 10) return error.InvalidHeader;
    const flags = first_payload[0];
    const width: u32 = limits.readU24LE(first_payload[4..7]) + 1;
    const height: u32 = limits.readU24LE(first_payload[7..10]) + 1;

    var container = Container{
        .info = .{
            .width = width,
            .height = height,
            .has_alpha = (flags & 0x10) != 0,
            .is_animated = (flags & 0x02) != 0,
            .format = .vp8x,
        },
    };

    var pos: usize = 20 + first_size;
    if ((first_size & 1) != 0 and pos < end) pos += 1;

    while (pos < end) {
        if (end - pos < 8) return error.Truncated;
        const fourcc = data[pos .. pos + 4];
        const chunk_size: usize = limits.readU32LE(data[pos + 4 .. pos + 8]);
        const payload_start = pos + 8;
        if (chunk_size > end - payload_start) return error.Truncated;
        const payload = data[payload_start .. payload_start + chunk_size];

        const payload_end = payload_start + chunk_size;
        pos = if ((chunk_size & 1) != 0 and payload_end < end) payload_end + 1 else payload_end;

        if (std.mem.eql(u8, fourcc, "ANIM")) {
            if (chunk_size < 6) return error.InvalidHeader;
            container.anim_bg_bgra = limits.readU32LE(payload[0..4]);
        } else if (std.mem.eql(u8, fourcc, "ANMF")) {
            if (container.info.is_animated and container.first_anmf == null) {
                container.first_anmf = payload;
            }
        } else if (std.mem.eql(u8, fourcc, "ALPH")) {
            if (!container.info.is_animated) {
                if (container.alph_chunk != null) return error.InvalidHeader;
                container.alph_chunk = payload;
            }
        } else if (std.mem.eql(u8, fourcc, "VP8 ")) {
            if (!container.info.is_animated) {
                if (container.vp8_chunk != null or container.vp8l_chunk != null) {
                    return error.InvalidHeader;
                }
                const dims = try parseVp8KeyHeader(payload);
                if (dims.width != container.info.width or dims.height != container.info.height) {
                    return error.InvalidHeader;
                }
                container.vp8_chunk = payload;
            }
        } else if (std.mem.eql(u8, fourcc, "VP8L")) {
            if (!container.info.is_animated) {
                if (container.vp8_chunk != null or container.vp8l_chunk != null) {
                    return error.InvalidHeader;
                }
                const hdr = try vp8l.parseHeader(payload);
                if (hdr.width != container.info.width or hdr.height != container.info.height) {
                    return error.InvalidHeader;
                }
                if (hdr.has_alpha) container.info.has_alpha = true;
                container.vp8l_chunk = payload;
            }
        }
        // Skip ICCP, EXIF, XMP , and any unknown chunks.
    }

    if (container.info.is_animated) {
        if (container.first_anmf == null) return error.InvalidHeader;
    } else {
        if (container.vp8_chunk == null and container.vp8l_chunk == null) {
            return error.InvalidHeader;
        }
        if (container.vp8l_chunk != null and container.alph_chunk != null) {
            return error.InvalidHeader;
        }
        if (container.alph_chunk != null) {
            container.info.has_alpha = true;
        }
    }

    return container;
}

test "getInfo handles 30-byte oversized VP8X header with zero allocations" {
    var buf: [30]u8 = @splat(0);
    @memcpy(buf[0..4], "RIFF");
    std.mem.writeInt(u32, buf[4..8], 22, .little);
    @memcpy(buf[8..16], "WEBPVP8X");
    std.mem.writeInt(u32, buf[16..20], 10, .little);
    const wm1: u32 = 65000 - 1;
    const hm1: u32 = 65000 - 1;
    buf[24] = @truncate(wm1);
    buf[25] = @truncate(wm1 >> 8);
    buf[26] = @truncate(wm1 >> 16);
    buf[27] = @truncate(hm1);
    buf[28] = @truncate(hm1 >> 8);
    buf[29] = @truncate(hm1 >> 16);

    const info = try getInfo(&buf);
    try std.testing.expectEqual(@as(u32, 65000), info.width);
    try std.testing.expectEqual(@as(u32, 65000), info.height);
    try std.testing.expectEqual(limits.Format.vp8x, info.format);
    try std.testing.expect(!info.has_alpha);
    try std.testing.expect(!info.is_animated);
}

test "parseContainer handles odd-size chunks, metadata skipping, and rejects malformed containers" {
    // VP8X (1x1) + odd-size EXIF (3 bytes + 1 pad) + odd-size VP8L (5 bytes at exact EOF, no pad)
    var data: [30 + 12 + 13]u8 = @splat(0);
    @memcpy(data[0..4], "RIFF");
    std.mem.writeInt(u32, data[4..8], @intCast(data.len - 8), .little);
    @memcpy(data[8..16], "WEBPVP8X");
    std.mem.writeInt(u32, data[16..20], 10, .little);
    // 1x1 -> wm1=0, hm1=0
    @memcpy(data[30..34], "EXIF");
    std.mem.writeInt(u32, data[34..38], 3, .little);
    @memcpy(data[38..41], "abc");
    data[41] = 0; // odd pad byte
    @memcpy(data[42..46], "VP8L");
    std.mem.writeInt(u32, data[46..50], 5, .little);
    data[50] = 0x2f; // 1x1 VP8L header (5 bytes, odd size at exact EOF)

    const c = try parseContainer(&data);
    try std.testing.expectEqual(@as(u32, 1), c.info.width);
    try std.testing.expectEqual(@as(u32, 1), c.info.height);
    try std.testing.expect(c.vp8l_chunk != null);
    try std.testing.expectEqual(@as(usize, 5), c.vp8l_chunk.?.len);

    // Reject truncated, bad magic, 0xffffffff chunk size.
    try std.testing.expectError(error.Truncated, getInfo(""));
    try std.testing.expectError(error.InvalidHeader, getInfo("NOT_RIFF_DATA"));
    var huge_chunk: [20]u8 = @splat(0);
    @memcpy(huge_chunk[0..4], "RIFF");
    std.mem.writeInt(u32, huge_chunk[4..8], 12, .little);
    @memcpy(huge_chunk[8..16], "WEBPVP8L");
    std.mem.writeInt(u32, huge_chunk[16..20], 0xffffffff, .little);
    try std.testing.expectError(error.Truncated, parseContainer(&huge_chunk));
}
