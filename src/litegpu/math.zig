//! Deterministic RNG, floating-point format helpers (bf16/f16/f32), Walsh-Hadamard H128,
//! and tight numeric parity checks for `litegpu-test` CPU reference implementations.
const std = @import("std");

pub const had_dim: usize = 128;
pub const had_scale: f32 = 0.08838834764831845;

/// Deterministic SplitMix64 generator for reproducible tiny GPU test inputs.
pub const Rng = struct {
    state: u64,

    pub fn init(seed: u64) Rng {
        return .{ .state = seed };
    }

    pub fn nextU64(self: *Rng) u64 {
        self.state +%= 0x9E3779B97F4A7C15;
        var z = self.state;
        z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
        z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
        return z ^ (z >> 31);
    }

    pub fn nextU32(self: *Rng) u32 {
        return @truncate(self.nextU64());
    }

    pub fn nextU16(self: *Rng) u16 {
        return @truncate(self.nextU64());
    }

    /// Uniform float in `[-scale, +scale]`.
    pub fn nextF32(self: *Rng, scale: f32) f32 {
        const u: u32 = @truncate(self.nextU64() >> 40); // 24-bit mantissa precision
        const unit = (@as(f32, @floatFromInt(u)) / 8388608.0) - 1.0; // [-1, 1)
        return unit * scale;
    }

    pub fn nextBf16(self: *Rng, scale: f32) u16 {
        return f32ToBf16Bits(self.nextF32(scale));
    }

    pub fn nextF16(self: *Rng, scale: f32) u16 {
        return f32ToF16Bits(self.nextF32(scale));
    }

    pub fn nextI8(self: *Rng, bound: i8) i8 {
        std.debug.assert(bound > 0);
        const span: u32 = @as(u32, @intCast(bound)) * 2 + 1;
        const v: i32 = @as(i32, @intCast(self.nextU32() % span)) - @as(i32, bound);
        return @intCast(v);
    }
};

/// IEEE-754 round-to-nearest-even `f32 -> bf16` bit pattern (matching Metal `bfloat(x)`).
pub fn f32ToBf16Bits(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if ((bits & 0x7FFFFFFF) > 0x7F800000) {
        return @truncate((bits >> 16) | 0x0040); // quiet NaN
    }
    const rounding_bias: u32 = 0x7FFF + ((bits >> 16) & 1);
    return @truncate((bits +% rounding_bias) >> 16);
}

pub fn bf16BitsToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub fn roundBf16(x: f32) f32 {
    return bf16BitsToF32(f32ToBf16Bits(x));
}

pub fn f32ToF16Bits(x: f32) u16 {
    return @bitCast(@as(f16, @floatCast(x)));
}

pub fn f16BitsToF32(bits: u16) f32 {
    return @floatCast(@as(f16, @bitCast(bits)));
}

pub fn roundF16(x: f32) f32 {
    return f16BitsToF32(f32ToF16Bits(x));
}

/// Normalized 128-point Walsh-Hadamard transform (`H128 * (1/sqrt(128))`), matching `trellis_h128` * `HAD_SCALE`.
pub fn hadamard128(v: *[had_dim]f32) void {
    var step: usize = 1;
    while (step < had_dim) : (step <<= 1) {
        var i: usize = 0;
        while (i < had_dim) : (i += step * 2) {
            for (0..step) |j| {
                const a = v[i + j];
                const b = v[i + j + step];
                v[i + j] = a + b;
                v[i + j + step] = a - b;
            }
        }
    }
    for (v) |*x| x.* *= had_scale;
}

/// Exact inverse of `LANE_ORDER_SLOT` in `src/exl3/kernels_source_f16.zig` for packing
/// a 128-element Hadamard block into EXL3 decode lane order (matching `PAIR_PREP_SOURCE` / `DECODE_MID_SOURCE`).
pub fn packBlockLaneOrder(linear: *const [had_dim]u16, dst_lane: *[had_dim]u16) void {
    for (0..32) |lane| {
        const lslot = (lane & 16) + ((lane & 7) >> 1) * 4 + ((lane & 15) >> 3) * 2 + (lane & 1);
        dst_lane[lslot] = linear[lane];
        dst_lane[lslot + 32] = linear[lane + 32];
        dst_lane[lslot + 64] = linear[lane + 64];
        dst_lane[lslot + 96] = linear[lane + 96];
    }
}

pub const CompareStats = struct {
    max_abs_err: f32 = 0.0,
    first_mismatch_idx: ?usize = null,
    got_at_mismatch: f32 = 0.0,
    want_at_mismatch: f32 = 0.0,
    nan_count: usize = 0,
    mismatch_count: usize = 0,

    pub fn ok(self: CompareStats) bool {
        return self.nan_count == 0 and self.mismatch_count == 0;
    }
};

pub fn compareF32(got: []const f32, want: []const f32, atol: f32, rtol: f32) CompareStats {
    std.debug.assert(got.len == want.len);
    var st: CompareStats = .{};
    for (got, want, 0..) |g, w, i| {
        if (!std.math.isFinite(g) or !std.math.isFinite(w)) {
            st.nan_count += 1;
            if (st.first_mismatch_idx == null) {
                st.first_mismatch_idx = i;
                st.got_at_mismatch = g;
                st.want_at_mismatch = w;
            }
            continue;
        }
        const diff = @abs(g - w);
        if (diff > st.max_abs_err) st.max_abs_err = diff;
        const tol = atol + rtol * @abs(w);
        if (diff > tol) {
            st.mismatch_count += 1;
            if (st.first_mismatch_idx == null) {
                st.first_mismatch_idx = i;
                st.got_at_mismatch = g;
                st.want_at_mismatch = w;
            }
        }
    }
    return st;
}

pub fn compareBf16Bits(got: []const u16, want_f32: []const f32, atol: f32, rtol: f32) CompareStats {
    std.debug.assert(got.len == want_f32.len);
    var st: CompareStats = .{};
    for (got, want_f32, 0..) |gb, w, i| {
        const g = bf16BitsToF32(gb);
        if (!std.math.isFinite(g) or !std.math.isFinite(w)) {
            st.nan_count += 1;
            if (st.first_mismatch_idx == null) {
                st.first_mismatch_idx = i;
                st.got_at_mismatch = g;
                st.want_at_mismatch = w;
            }
            continue;
        }
        const diff = @abs(g - w);
        if (diff > st.max_abs_err) st.max_abs_err = diff;
        const tol = atol + rtol * @abs(w);
        if (diff > tol) {
            st.mismatch_count += 1;
            if (st.first_mismatch_idx == null) {
                st.first_mismatch_idx = i;
                st.got_at_mismatch = g;
                st.want_at_mismatch = w;
            }
        }
    }
    return st;
}

pub fn compareF16Bits(got: []const u16, want_f32: []const f32, atol: f32, rtol: f32) CompareStats {
    std.debug.assert(got.len == want_f32.len);
    var st: CompareStats = .{};
    for (got, want_f32, 0..) |gb, w, i| {
        const g = f16BitsToF32(gb);
        if (!std.math.isFinite(g) or !std.math.isFinite(w)) {
            st.nan_count += 1;
            if (st.first_mismatch_idx == null) {
                st.first_mismatch_idx = i;
                st.got_at_mismatch = g;
                st.want_at_mismatch = w;
            }
            continue;
        }
        const diff = @abs(g - w);
        if (diff > st.max_abs_err) st.max_abs_err = diff;
        const tol = atol + rtol * @abs(w);
        if (diff > tol) {
            st.mismatch_count += 1;
            if (st.first_mismatch_idx == null) {
                st.first_mismatch_idx = i;
                st.got_at_mismatch = g;
                st.want_at_mismatch = w;
            }
        }
    }
    return st;
}

pub fn compareU16Exact(got: []const u16, want: []const u16) CompareStats {
    std.debug.assert(got.len == want.len);
    var st: CompareStats = .{};
    for (got, want, 0..) |g, w, i| {
        if (g != w) {
            st.mismatch_count += 1;
            const diff = @abs(bf16BitsToF32(g) - bf16BitsToF32(w));
            if (diff > st.max_abs_err) st.max_abs_err = diff;
            if (st.first_mismatch_idx == null) {
                st.first_mismatch_idx = i;
                st.got_at_mismatch = @floatFromInt(g);
                st.want_at_mismatch = @floatFromInt(w);
            }
        }
    }
    return st;
}

pub fn sigmoidF32(x: f32) f32 {
    const y = 1.0 / (1.0 + @exp(@abs(x)));
    return if (x < 0.0) y else 1.0 - y;
}

pub fn siluF32(x: f32) f32 {
    return x * sigmoidF32(x);
}

test "litegpu math: bf16 round-to-nearest-even, H128 involution, and error stats" {
    const t = std.testing;
    // Exact bf16 values round-trip cleanly; half-way tie rounds to even LSB.
    try t.expectEqual(@as(u16, 0x3F80), f32ToBf16Bits(1.0));
    try t.expectEqual(@as(f32, 1.0), bf16BitsToF32(0x3F80));
    const tie_even: f32 = @bitCast(@as(u32, 0x3F80_8000)); // between 0x3F80 (even) and 0x3F81 (odd)
    try t.expectEqual(@as(u16, 0x3F80), f32ToBf16Bits(tie_even));
    const tie_odd: f32 = @bitCast(@as(u32, 0x3F81_8000)); // between 0x3F81 (odd) and 0x3F82 (even)
    try t.expectEqual(@as(u16, 0x3F82), f32ToBf16Bits(tie_odd));

    // H128 is orthogonal & symmetric: applying it twice recovers the input.
    var rng = Rng.init(42);
    var orig: [had_dim]f32 = undefined;
    for (&orig) |*v| v.* = rng.nextF32(1.0);
    var vec = orig;
    hadamard128(&vec);
    hadamard128(&vec);
    const st = compareF32(&vec, &orig, 1e-5, 0.0);
    try t.expect(st.ok());

    // NaN detection and mismatch indexing.
    const a = [_]f32{ 1.0, 2.0, std.math.nan(f32), 4.0 };
    const b = [_]f32{ 1.0, 2.5, 3.0, 4.0 };
    const bad = compareF32(&a, &b, 1e-3, 0.0);
    try t.expect(!bad.ok());
    try t.expectEqual(@as(?usize, 1), bad.first_mismatch_idx);
    try t.expectEqual(@as(usize, 1), bad.nan_count);
    try t.expectEqual(@as(usize, 1), bad.mismatch_count);
}
