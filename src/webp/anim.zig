//! Animated WebP (`ANIM` / `ANMF`) first-frame canvas decoder (RFC 9649 §2.7.1).
//! Zero mutable globals.
const std = @import("std");
const limits = @import("limits.zig");
const riff = @import("riff.zig");
const vp8l = @import("vp8l.zig");
const alpha = @import("alpha.zig");

pub const Vp8DecodeFn = *const fn (
    std.mem.Allocator,
    []const u8,
    ?[]const u8,
    []u8,
    limits.PixelFormat,
) limits.Error!limits.Dims;

/// Decodes the first `ANMF` frame of an animated WebP container onto the canvas in `out`,
/// filling the canvas with the `ANIM` background color and compositing the frame at
/// `(frame_x, frame_y, frame_w, frame_h)` using either overwrite (`no_blend`) or
/// Porter-Duff source-over alpha blending.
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
    const flags: u8 = anmf[15];
    const no_blend: bool = (flags & 0x02) != 0;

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
            if (alph_chunk != null) return error.InvalidHeader;
            alph_chunk = payload;
        } else if (std.mem.eql(u8, fourcc, "VP8 ")) {
            if (vp8_chunk != null or vp8l_chunk != null) return error.InvalidHeader;
            vp8_chunk = payload;
        } else if (std.mem.eql(u8, fourcc, "VP8L")) {
            if (vp8_chunk != null or vp8l_chunk != null) return error.InvalidHeader;
            vp8l_chunk = payload;
        }
    }

    if (vp8_chunk == null and vp8l_chunk == null) return error.InvalidHeader;
    if (vp8l_chunk != null and alph_chunk != null) return error.InvalidHeader;

    // Decode frame pixels into a temporary RGBA buffer.
    const frame_rgba = try allocator.alloc(u8, frame_rgba_len);
    defer allocator.free(frame_rgba);

    const decoded_dims: limits.Dims = if (vp8l_chunk) |chunk| blk: {
        const hdr = try vp8l.parseHeader(chunk);
        if (hdr.width != fw or hdr.height != fh) return error.CorruptBitstream;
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

    // Extract ANIM background color (BGRA little-endian: byte0=B, byte1=G, byte2=R, byte3=A).
    const bg = container.anim_bg_bgra;
    const bg_b: u8 = @truncate(bg);
    const bg_g: u8 = @truncate(bg >> 8);
    const bg_r: u8 = @truncate(bg >> 16);
    const bg_a: u8 = @truncate(bg >> 24);

    // Fill canvas with background color.
    const ch = fmt.channels();
    const total_canvas_px: usize = @as(usize, canvas_w) * @as(usize, canvas_h);
    if (fmt == .rgb) {
        var i: usize = 0;
        while (i < total_canvas_px) : (i += 1) {
            const off = i * 3;
            out[off + 0] = bg_r;
            out[off + 1] = bg_g;
            out[off + 2] = bg_b;
        }
    } else {
        var i: usize = 0;
        while (i < total_canvas_px) : (i += 1) {
            const off = i * 4;
            out[off + 0] = bg_r;
            out[off + 1] = bg_g;
            out[off + 2] = bg_b;
            out[off + 3] = bg_a;
        }
    }

    // Place / composite first frame onto canvas at (fx, fy).
    const cw: usize = canvas_w;
    const fw_usize: usize = fw;
    const fh_usize: usize = fh;

    for (0..fh_usize) |row| {
        const dst_row_px = (fy + row) * cw + fx;
        const src_row_px = row * fw_usize;
        for (0..fw_usize) |col| {
            const s_off = (src_row_px + col) * 4;
            const d_off = (dst_row_px + col) * ch;

            const sr = frame_rgba[s_off + 0];
            const sg = frame_rgba[s_off + 1];
            const sb = frame_rgba[s_off + 2];
            const sa = frame_rgba[s_off + 3];

            if (no_blend or sa == 255) {
                out[d_off + 0] = sr;
                out[d_off + 1] = sg;
                out[d_off + 2] = sb;
                if (fmt == .rgba) out[d_off + 3] = sa;
            } else if (sa == 0) {
                // Keep canvas background pixel untouched.
            } else {
                // Exact Porter-Duff source-over onto canvas background (bg_r, bg_g, bg_b, bg_a).
                const sa32: u32 = sa;
                const da32: u32 = bg_a;
                const inv_sa: u32 = 255 - sa32;
                const out_a_255: u32 = sa32 * 255 + da32 * inv_sa;
                const out_a: u8 = @intCast((out_a_255 + 127) / 255);
                const out_r: u8 = @intCast((@as(u32, sr) * sa32 * 255 + @as(u32, bg_r) * da32 * inv_sa + out_a_255 / 2) / out_a_255);
                const out_g: u8 = @intCast((@as(u32, sg) * sa32 * 255 + @as(u32, bg_g) * da32 * inv_sa + out_a_255 / 2) / out_a_255);
                const out_b: u8 = @intCast((@as(u32, sb) * sa32 * 255 + @as(u32, bg_b) * da32 * inv_sa + out_a_255 / 2) / out_a_255);
                out[d_off + 0] = out_r;
                out[d_off + 1] = out_g;
                out[d_off + 2] = out_b;
                if (fmt == .rgba) out[d_off + 3] = out_a;
            }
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

test "decodeFirstFrame composites offset VP8+ALPH frame onto ANIM background and checks bounds" {
    const a = std.testing.allocator;

    // Build an ANMF chunk: frame_x = 2 (stored as 1), frame_y = 2 (stored as 1),
    // frame_w = 2 (stored as 1), frame_h = 2 (stored as 1), blend = 0 (source-over).
    // Sub-chunks: ALPH (5B raw none, padded to 6B) + VP8 (4B dummy for stub).
    var anmf: [16 + 8 + 6 + 8 + 4]u8 = @splat(0);
    anmf[0] = 1; // x = 2
    anmf[3] = 1; // y = 2
    anmf[6] = 1; // w = 2
    anmf[9] = 1; // h = 2
    anmf[15] = 0; // blend enabled (Porter-Duff source-over)
    @memcpy(anmf[16..20], "ALPH");
    std.mem.writeInt(u32, anmf[20..24], 5, .little);
    anmf[24] = 0x00; // raw, no filter
    anmf[25] = 255; // opaque
    anmf[26] = 0; // fully transparent
    anmf[27] = 128; // half alpha
    anmf[28] = 255; // opaque
    anmf[29] = 0; // odd pad
    @memcpy(anmf[30..34], "VP8 ");
    std.mem.writeInt(u32, anmf[34..38], 4, .little);

    // Canvas 4x4, ANIM bg BGRA = (B=10, G=20, R=30, A=255) = 0xff1e140a
    const container = riff.Container{
        .info = .{ .width = 4, .height = 4, .has_alpha = true, .is_animated = true, .format = .vp8x },
        .anim_bg_bgra = 0xff1e140a,
        .first_anmf = &anmf,
    };

    var out: [4 * 4 * 4]u8 = undefined;
    try decodeFirstFrame(a, container, &out, .rgba, stubVp8Decode);

    // (0,0) should be ANIM background (R=30, G=20, B=10, A=255).
    try std.testing.expectEqualSlices(u8, &[_]u8{ 30, 20, 10, 255 }, out[0..4]);
    // (2,2) -> frame(0,0) alpha=255 -> (200, 40, 20, 255).
    const off_2_2 = (2 * 4 + 2) * 4;
    try std.testing.expectEqualSlices(u8, &[_]u8{ 200, 40, 20, 255 }, out[off_2_2 .. off_2_2 + 4]);
    // (3,2) -> frame(1,0) alpha=0 -> background preserved (30, 20, 10, 255).
    const off_3_2 = (2 * 4 + 3) * 4;
    try std.testing.expectEqualSlices(u8, &[_]u8{ 30, 20, 10, 255 }, out[off_3_2 .. off_3_2 + 4]);
    // (2,3) -> frame(0,1) alpha=128 blended onto opaque bg (30, 20, 10, 255).
    const off_2_3 = (3 * 4 + 2) * 4;
    try std.testing.expectEqual(@as(u8, 255), out[off_2_3 + 3]);
    try std.testing.expectEqual(@as(u8, 115), out[off_2_3 + 0]);

    // Out-of-bounds ANMF rect (canvas 3x3 < 2+2) must be rejected cleanly.
    const oob_container = riff.Container{
        .info = .{ .width = 3, .height = 3, .has_alpha = true, .is_animated = true, .format = .vp8x },
        .anim_bg_bgra = 0,
        .first_anmf = &anmf,
    };
    try std.testing.expectError(error.CorruptBitstream, decodeFirstFrame(a, oob_container, &out, .rgba, stubVp8Decode));
}
