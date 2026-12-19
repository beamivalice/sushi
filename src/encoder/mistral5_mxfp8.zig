//! Mistral 5 MXFP8 grid: BF16 weights paired with a block-32 `.qscale_weight` are served as
//! FP8 E4M3 codes times a UE8M0 scale. The raw-checkpoint loader and the packer share this rounding.
const std = @import("std");
fn expectError(expected: anyerror, actual: anytype) !void {
    if (actual) |_| {
        const Payload = @typeInfo(@TypeOf(actual)).error_union.payload;
        std.debug.print("expected error.{s}, found a {s}\n", .{ @errorName(expected), @typeName(Payload) });
        return error.TestExpectedError;
    } else |err| if (err != expected) {
        std.debug.print("expected error.{s}, found error.{s}\n", .{ @errorName(expected), @errorName(err) });
        return error.TestUnexpectedError;
    }
}

/// UE8M0 code of a positive normal power-of-two F32 scale.
pub fn exponent(value: f32) !u8 {
    const bits: u32 = @bitCast(value);
    const e: u8 = @truncate(bits >> 23);
    if (bits & 0x807fffff != 0 or e == 0 or e == 255) return error.InvalidScale;
    return e;
}

/// BF16 and E8M0 share the same exponent bias. Normalize subnormals and shift
/// the significand directly to round once to nearest-even, including across
/// the E4M3 normal boundary. Magnitudes above 448 saturate.
pub fn quantize(input: []const u16, scales: []const u8, codes: []u8) !void {
    if (input.len != codes.len or input.len != scales.len * 32) return error.InvalidWeightShape;
    for (scales, 0..) |s, i| {
        if (s == 0 or s == 255) return error.InvalidScale;
        for (input[i * 32 ..][0..32], codes[i * 32 ..][0..32]) |bits, *code| {
            const sign: u8 = @intCast((bits >> 8) & 128);
            const mag: u16 = bits & 0x7fff;
            if (mag == 0) {
                code.* = sign;
                continue;
            }
            const e: i16 = @intCast((mag >> 7) & 255);
            if (e == 255) return error.NonFiniteSourceWeight;
            var power: i16 = undefined;
            var mant: u16 = undefined;
            if (e == 0) {
                const m7: u8 = @truncate(mag & 127);
                const lz: u4 = @clz(m7);
                power = 1 - @as(i16, lz) - @as(i16, s);
                mant = @as(u16, m7) << lz;
            } else {
                power = e - @as(i16, s);
                mant = (mag & 127) | 128;
            }
            const shift: u4 = @intCast(std.math.clamp(-power - 2, 4, 9));
            const half = @as(u16, 1) << (shift - 1);
            const rounded = (mant + half - 1 + ((mant >> shift) & 1)) >> shift;
            const base: u16 = @intCast(@max(power + 6, 0) * 8);
            code.* = sign | @as(u8, @intCast(@min(126, base + rounded)));
        }
    }
}

pub fn dequantize(codes: []const u8, scales: []const u8, output: []u16) !void {
    if (codes.len != output.len or codes.len != scales.len * 32) return error.InvalidWeightShape;
    for (codes, output, 0..) |code, *out, i| {
        const s = scales[i / 32];
        if (s == 0 or s == 255) return error.InvalidScale;
        const mag = code & 127;
        if (mag == 127) return error.NonFiniteSourceWeight;
        const value: f32 = if (mag < 8) @as(f32, @floatFromInt(mag)) / 512 else @bitCast((@as(u32, mag) + 960) << 20);
        const scale: f32 = @bitCast(@as(u32, s) << 23);
        const max_bf16: f32 = @bitCast(@as(u32, 0x7f7f_0000));
        const prod = @min(value * scale, max_bf16);
        const bits: u32 = @bitCast(prod);
        const rounded = @min(@as(u16, @intCast((bits + 0x7fff + ((bits >> 16) & 1)) >> 16)), 0x7f7f);
        out.* = (@as(u16, code & 128) << 8) | rounded;
    }
}

const testing = std.testing;

test "mistral5 MXFP8 block-32 scale conversion, rounding, zeros, subnormals, and BF16 dequant" {
    try expectError(error.InvalidScale, exponent(1.5));
    try expectError(error.InvalidScale, exponent(0));
    const scales = [_]u8{ try exponent(0.5), try exponent(2) };
    var input: [64]u16 = @splat(0x3f80);
    input[0] = 0xbf88;
    input[1] = 0x3f98;
    input[2] = 0x3a80;
    input[63] = 0x4480;
    var codes: [64]u8 = undefined;
    try quantize(&input, &scales, &codes);
    try testing.expectEqualSlices(u8, &.{ 0xc0, 0x42, 1 }, codes[0..3]);
    try testing.expectEqual(0x40, codes[31]);
    try testing.expectEqual(0x30, codes[32]);
    try testing.expectEqual(0x7e, codes[63]);
    var output: [64]u16 = undefined;
    try dequantize(&codes, &scales, &output);
    input[0] = 0xbf80;
    input[1] = 0x3fa0;
    input[2] = 0x3a80;
    input[63] = 0x4460;
    try testing.expectEqualSlices(u16, &input, &output);

    // Exact zeros and BF16 subnormals at tiny E8M0 scale (s = 1 -> 2^-126).
    var tiny_in: [32]u16 = @splat(0x0000);
    tiny_in[1] = 0x8000; // -0.0
    tiny_in[2] = 0x0001; // 2^-133 -> / 2^-126 = 2^-7 = 4/512 -> code 4
    tiny_in[3] = 0x0002; // 2^-132 -> / 2^-126 = 2^-6 -> code 8
    tiny_in[4] = 0x0040; // 2^-127 -> / 2^-126 = 0.5 -> code 48
    var tiny_codes: [32]u8 = undefined;
    try quantize(&tiny_in, &.{1}, &tiny_codes);
    try testing.expectEqualSlices(u8, &.{ 0x00, 0x80, 4, 8, 48 }, tiny_codes[0..5]);

    var bad: [32]u16 = @splat(0x3f80);
    for ([_]u16{ 0x7f80, 0xff80, 0x7fc0 }) |non_finite| {
        bad[5] = non_finite;
        try expectError(error.NonFiniteSourceWeight, quantize(&bad, &.{127}, &tiny_codes));
    }

    // High UE8M0 scales (s >= 247) clamp E4M3 max values to max finite BF16 instead of ±Inf.
    var hi_codes: [32]u8 = @splat(0x00);
    hi_codes[0] = 0x7e;
    hi_codes[1] = 0xfe;
    var hi_out: [32]u16 = undefined;
    for ([_]u8{ 247, 254 }) |s_hi| {
        try dequantize(&hi_codes, &.{s_hi}, &hi_out);
        try testing.expectEqual(@as(u16, 0x7f7f), hi_out[0]);
        try testing.expectEqual(@as(u16, 0xff7f), hi_out[1]);
        try testing.expectEqual(@as(u16, 0x0000), hi_out[2]);
    }
}
