//! Animated WebP (`ANIM` / `ANMF`) first-frame canvas decoder (RFC 9649 §2.7.1).
//! Zero mutable globals.
const std = @import("std");
const limits = @import("limits.zig");
const riff = @import("riff.zig");
const vp8l = @import("vp8l.zig");
const alpha = @import("alpha.zig");
const expectError = @import("test_expect.zig").expectError;

pub const Vp8DecodeFn = *const fn (
    std.mem.Allocator,
    []const u8,
    ?[]const u8,
    []u8,
    limits.PixelFormat,
) limits.Error!limits.Dims;

/// Decodes the first `ANMF` frame of an animated WebP container onto the canvas in `out`,
/// clearing the Frame-0 canvas to transparent black `(0, 0, 0, 0)` (matching `libwebp`
/// `WebPAnimDecoder` and macOS ImageIO, treating `ANIM.bgcolor` as a viewer hint per
/// RFC 9649 §2.7.1) and placing the frame at `(frame_x, frame_y, frame_w, frame_h)`.
pub fn decodeFirstFrame(
    allocator: std.mem.Allocator,
    container: riff.Container,
    out: []u8,
    fmt: limits.PixelFormat,
    vp8_decode: Vp8DecodeFn,
) limits.Error!void {
    const canvas_w = container.info.width;
    const canvas_h = container.info.height;
    const out_needed = try limits.checkedOutBytes(canvas_w, canvas_h, fmt);
    if (out.len < out_needed) return error.BufferTooSmall;

    const anmf = container.first_anmf orelse return error.InvalidHeader;
    if (anmf.len < 16) return error.Truncated;

    const frame_x_u64: u64 = @as(u64, limits.readU24LE(anmf[0..3])) * 2;
    const frame_y_u64: u64 = @as(u64, limits.readU24LE(anmf[3..6])) * 2;
    const frame_w_u64: u64 = @as(u64, limits.readU24LE(anmf[6..9])) + 1;
    const frame_h_u64: u64 = @as(u64, limits.readU24LE(anmf[9..12])) + 1;

    if (frame_x_u64 + frame_w_u64 > @as(u64, canvas_w)) return error.CorruptBitstream;
    if (frame_y_u64 + frame_h_u64 > @as(u64, canvas_h)) return error.CorruptBitstream;

    const fx: usize = @intCast(frame_x_u64);
    const fy: usize = @intCast(frame_y_u64);
    const fw: u32 = @intCast(frame_w_u64);
    const fh: u32 = @intCast(frame_h_u64);
    const frame_rgba_len = try limits.checkedOutBytes(fw, fh, .rgba);

    // Parse sub-chunks inside ANMF payload (after 16-byte ANMF header).
    var vp8_chunk: ?[]const u8 = null;
    var vp8l_chunk: ?[]const u8 = null;
    var alph_chunk: ?[]const u8 = null;

    var pos: usize = 16;
    while (pos < anmf.len) {
        if (anmf.len - pos < 8) return error.Truncated;
        const fourcc = anmf[pos .. pos + 4];
        const chunk_size: usize = limits.readU32LE(anmf[pos + 4 .. pos + 8]);
        const payload_start = pos + 8;
        if (chunk_size > anmf.len - payload_start) return error.Truncated;
        const payload = anmf[payload_start .. payload_start + chunk_size];

        const payload_end = payload_start + chunk_size;
        pos = if ((chunk_size & 1) != 0 and payload_end < anmf.len) payload_end + 1 else payload_end;

        if (std.mem.eql(u8, fourcc, "ALPH")) {
            if (alph_chunk != null or vp8_chunk != null or vp8l_chunk != null) return error.InvalidHeader;
            alph_chunk = payload;
        } else if (std.mem.eql(u8, fourcc, "VP8 ")) {
            if (vp8_chunk != null or vp8l_chunk != null) return error.InvalidHeader;
            vp8_chunk = payload;
        } else if (std.mem.eql(u8, fourcc, "VP8L")) {
            if (vp8_chunk != null or vp8l_chunk != null or alph_chunk != null) return error.InvalidHeader;
            vp8l_chunk = payload;
        }
    }

    if (vp8_chunk == null and vp8l_chunk == null) return error.InvalidHeader;
    if (vp8l_chunk != null and alph_chunk != null) return error.InvalidHeader;

    // Validate embedded frame header dimensions before allocating or invoking sub-decoders.
    if (vp8l_chunk) |chunk| {
        const hdr = try vp8l.parseHeader(chunk);
        if (hdr.width != fw or hdr.height != fh) return error.CorruptBitstream;
    } else if (vp8_chunk) |chunk| {
        const hdr = try riff.parseVp8KeyHeader(chunk);
        if (hdr.width != fw or hdr.height != fh) return error.CorruptBitstream;
    }

    // Decode frame pixels into a temporary RGBA buffer.
    const frame_rgba = try allocator.alloc(u8, frame_rgba_len);
    defer allocator.free(frame_rgba);

    const decoded_dims: limits.Dims = if (vp8l_chunk) |chunk| blk: {
        break :blk try vp8l.decode(allocator, chunk, frame_rgba, .rgba);
    } else if (vp8_chunk) |chunk| blk: {
        if (alph_chunk) |achunk| {
            const alpha_plane = try alpha.decode(allocator, achunk, fw, fh);
            defer allocator.free(alpha_plane);
            break :blk try vp8_decode(allocator, chunk, alpha_plane, frame_rgba, .rgba);
        }
        break :blk try vp8_decode(allocator, chunk, null, frame_rgba, .rgba);
    } else unreachable;

    if (decoded_dims.width != fw or decoded_dims.height != fh) {
        return error.CorruptBitstream;
    }

    // Clear Frame-0 canvas to transparent black (0, 0, 0, 0) matching libwebp WebPAnimDecoder
    // and macOS ImageIO (ANIM.bgcolor is a viewer-only canvas hint per RFC 9649 §2.7.1).
    @memset(out[0..out_needed], 0);

    // Place first frame onto the transparent canvas at (fx, fy).
    // For Frame 0 over transparent (0,0,0,0), WebPAnimDecoder copies frame pixels directly
    // regardless of the blend bit.
    const ch = fmt.channels();
    const cw: usize = canvas_w;
    const fw_usize: usize = fw;
    const fh_usize: usize = fh;

    for (0..fh_usize) |row| {
        const dst_row_px = (fy + row) * cw + fx;
        const src_row_px = row * fw_usize;
        for (0..fw_usize) |col| {
            const s_off = (src_row_px + col) * 4;
            const d_off = (dst_row_px + col) * ch;

            out[d_off + 0] = frame_rgba[s_off + 0];
            out[d_off + 1] = frame_rgba[s_off + 1];
            out[d_off + 2] = frame_rgba[s_off + 2];
            if (fmt == .rgba) out[d_off + 3] = frame_rgba[s_off + 3];
        }
    }
}

fn stubVp8Decode(
    _: std.mem.Allocator,
    _: []const u8,
    alpha_plane: ?[]const u8,
    out: []u8,
    fmt: limits.PixelFormat,
) limits.Error!limits.Dims {
    // 2x2 solid red stub for testing ANMF VP8+ALPH wiring standalone.
    const ch = fmt.channels();
    if (out.len < 4 * ch) return error.BufferTooSmall;
    for (0..4) |i| {
        out[i * ch + 0] = 200;
        out[i * ch + 1] = 40;
        out[i * ch + 2] = 20;
        if (fmt == .rgba) {
            out[i * ch + 3] = if (alpha_plane) |ap| ap[i] else 255;
        }
    }
    return .{ .width = 2, .height = 2 };
}

test {
    // Pull in all sibling lossless/container module tests for standalone `zig test src/webp/anim.zig`.
    _ = riff;
    _ = vp8l;
    _ = alpha;
    _ = @import("vp8l_huffman.zig");
    _ = @import("vp8l_transforms.zig");
}

test "decodeFirstFrame clears Frame-0 canvas to transparent black and checks bounds" {
    const a = std.testing.allocator;

    // Build an ANMF chunk: frame_x = 2 (stored as 1), frame_y = 2 (stored as 1),
    // frame_w = 2 (stored as 1), frame_h = 2 (stored as 1), blend = 0.
    // Sub-chunks: ALPH (5B raw none, padded to 6B) + VP8 (10B valid 2x2 keyframe header).
    var anmf: [16 + 8 + 6 + 8 + 10]u8 = @splat(0);
    anmf[0] = 1; // x = 2
    anmf[3] = 1; // y = 2
    anmf[6] = 1; // w = 2
    anmf[9] = 1; // h = 2
    anmf[15] = 0; // blend enabled
    @memcpy(anmf[16..20], "ALPH");
    std.mem.writeInt(u32, anmf[20..24], 5, .little);
    anmf[24] = 0x00; // raw, no filter
    anmf[25] = 255; // opaque
    anmf[26] = 0; // fully transparent
    anmf[27] = 128; // half alpha
    anmf[28] = 255; // opaque
    anmf[29] = 0; // odd pad
    @memcpy(anmf[30..34], "VP8 ");
    std.mem.writeInt(u32, anmf[34..38], 10, .little);
    anmf[38] = 0x30; // keyframe, version=0, show_frame=1
    anmf[41] = 0x9d;
    anmf[42] = 0x01;
    anmf[43] = 0x2a;
    std.mem.writeInt(u16, anmf[44..46], 2, .little);
    std.mem.writeInt(u16, anmf[46..48], 2, .little);

    // Canvas 4x4, ANIM bg BGRA = (B=10, G=20, R=30, A=255) — viewer hint only; Frame-0 canvas is (0,0,0,0).
    const container = riff.Container{
        .info = .{ .width = 4, .height = 4, .has_alpha = true, .is_animated = true, .format = .vp8x },
        .anim_bg_bgra = 0xff1e140a,
        .first_anmf = &anmf,
    };

    var out: [4 * 4 * 4]u8 = undefined;
    try decodeFirstFrame(a, container, &out, .rgba, stubVp8Decode);

    // (0,0) outside frame is transparent black (0, 0, 0, 0) matching libwebp WebPAnimDecoder.
    try std.testing.expectEqualSlices(u8, &[_]u8{ 0, 0, 0, 0 }, out[0..4]);
    // (2,2) -> frame(0,0) alpha=255 -> (200, 40, 20, 255).
    const off_2_2 = (2 * 4 + 2) * 4;
    try std.testing.expectEqualSlices(u8, &[_]u8{ 200, 40, 20, 255 }, out[off_2_2 .. off_2_2 + 4]);
    // (3,2) -> frame(1,0) alpha=0 -> (200, 40, 20, 0).
    const off_3_2 = (2 * 4 + 3) * 4;
    try std.testing.expectEqualSlices(u8, &[_]u8{ 200, 40, 20, 0 }, out[off_3_2 .. off_3_2 + 4]);
    // (2,3) -> frame(0,1) alpha=128 -> (200, 40, 20, 128).
    const off_2_3 = (3 * 4 + 2) * 4;
    try std.testing.expectEqualSlices(u8, &[_]u8{ 200, 40, 20, 128 }, out[off_2_3 .. off_2_3 + 4]);

    // Out-of-bounds ANMF rect (canvas 3x3 < 2+2) must be rejected cleanly.
    const oob_container = riff.Container{
        .info = .{ .width = 3, .height = 3, .has_alpha = true, .is_animated = true, .format = .vp8x },
        .anim_bg_bgra = 0,
        .first_anmf = &anmf,
    };
    try expectError(error.CorruptBitstream, decodeFirstFrame(a, oob_container, &out, .rgba, stubVp8Decode));

    // ANMF with VP8 header dimensions (16x12) mismatching ANMF (2x2) returns CorruptBitstream, not BufferTooSmall.
    var bad_dims = anmf;
    std.mem.writeInt(u16, bad_dims[44..46], 16, .little);
    std.mem.writeInt(u16, bad_dims[46..48], 12, .little);
    const bad_dims_container = riff.Container{
        .info = .{ .width = 4, .height = 4, .has_alpha = true, .is_animated = true, .format = .vp8x },
        .first_anmf = &bad_dims,
    };
    try expectError(error.CorruptBitstream, decodeFirstFrame(a, bad_dims_container, &out, .rgba, stubVp8Decode));

    // ANMF with ALPH appearing after VP8 must be rejected with InvalidHeader.
    var bad_order: [16 + 8 + 10 + 8 + 6]u8 = @splat(0);
    bad_order[6] = 1; // w = 2
    bad_order[9] = 1; // h = 2
    @memcpy(bad_order[16..20], "VP8 ");
    std.mem.writeInt(u32, bad_order[20..24], 10, .little);
    bad_order[24] = 0x30;
    bad_order[27] = 0x9d;
    bad_order[28] = 0x01;
    bad_order[29] = 0x2a;
    std.mem.writeInt(u16, bad_order[30..32], 2, .little);
    std.mem.writeInt(u16, bad_order[32..34], 2, .little);
    @memcpy(bad_order[34..38], "ALPH");
    std.mem.writeInt(u32, bad_order[38..42], 5, .little);
    const bad_order_container = riff.Container{
        .info = .{ .width = 4, .height = 4, .has_alpha = true, .is_animated = true, .format = .vp8x },
        .first_anmf = &bad_order,
    };
    try expectError(error.InvalidHeader, decodeFirstFrame(a, bad_order_container, &out, .rgba, stubVp8Decode));
}
