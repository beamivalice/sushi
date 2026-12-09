//! SIMD and NEON-accelerated typed slice reduction kernels for JACCL collectives.
const std = @import("std");
const common = @import("common.zig");
const c = common.c;
const DType = common.DType;

pub inline fn bf16ToF32(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

pub inline fn f32ToBf16(v: f32) u16 {
    const u: u32 = @bitCast(v);
    if ((u & 0x7fff_ffff) > 0x7f80_0000) return @truncate((u >> 16) | 0x0040);
    const bias: u32 = 0x7fff +% ((u >> 16) & 1);
    return @truncate((u +% bias) >> 16);
}

pub fn reduceCopySlice(comptime dt: DType, src_bytes: []const u8, dst_bytes: []u8) void {
    @memcpy(dst_bytes[0..src_bytes.len], src_bytes);
    _ = dt;
}

pub fn reduceAddSlice(comptime dt: DType, src_bytes: []const u8, dst_bytes: []u8) void {
    if (src_bytes.len < dt.elemBytes()) return;
    std.debug.assert(dst_bytes.len >= src_bytes.len);
    switch (dt) {
        .f32 => {
            const s: [*]const f32 = @ptrCast(@alignCast(src_bytes.ptr));
            const d: [*]f32 = @ptrCast(@alignCast(dst_bytes.ptr));
            const n = src_bytes.len / 4;
            const Vec8 = @Vector(8, f32);
            var i: usize = 0;
            while (i + 8 <= n) : (i += 8) {
                const dv = @as(*align(1) const Vec8, @ptrCast(d + i)).*;
                const sv = @as(*align(1) const Vec8, @ptrCast(s + i)).*;
                @as(*align(1) Vec8, @ptrCast(d + i)).* = dv + sv;
            }
            while (i < n) : (i += 1) d[i] += s[i];
        },
        .u32 => {
            const s: [*]const u32 = @ptrCast(@alignCast(src_bytes.ptr));
            const d: [*]u32 = @ptrCast(@alignCast(dst_bytes.ptr));
            const n = src_bytes.len / 4;
            const Vec8 = @Vector(8, u32);
            var i: usize = 0;
            while (i + 8 <= n) : (i += 8) {
                const dv = @as(*align(1) const Vec8, @ptrCast(d + i)).*;
                const sv = @as(*align(1) const Vec8, @ptrCast(s + i)).*;
                @as(*align(1) Vec8, @ptrCast(d + i)).* = dv +% sv;
            }
            while (i < n) : (i += 1) d[i] +%= s[i];
        },
        .bf16 => {
            const s: [*]const u16 = @ptrCast(@alignCast(src_bytes.ptr));
            const d: [*]u16 = @ptrCast(@alignCast(dst_bytes.ptr));
            c.ibv_shim_bf16_sum_inplace(s, d, src_bytes.len / 2);
        },
        .f16 => {
            const s: [*]const f16 = @ptrCast(@alignCast(src_bytes.ptr));
            const d: [*]f16 = @ptrCast(@alignCast(dst_bytes.ptr));
            const n = src_bytes.len / 2;
            const V8h = @Vector(8, f16);
            const V8f = @Vector(8, f32);
            var i: usize = 0;
            while (i + 8 <= n) : (i += 8) {
                const dv: V8f = @floatCast(@as(*align(1) const V8h, @ptrCast(d + i)).*);
                const sv: V8f = @floatCast(@as(*align(1) const V8h, @ptrCast(s + i)).*);
                @as(*align(1) V8h, @ptrCast(d + i)).* = @floatCast(dv + sv);
            }
            while (i < n) : (i += 1) d[i] = @floatCast(@as(f32, d[i]) + @as(f32, s[i]));
        },
        .u8 => {
            const n = src_bytes.len;
            const Vec16 = @Vector(16, u8);
            var i: usize = 0;
            while (i + 16 <= n) : (i += 16) {
                const dv = @as(*align(1) const Vec16, @ptrCast(dst_bytes.ptr + i)).*;
                const sv = @as(*align(1) const Vec16, @ptrCast(src_bytes.ptr + i)).*;
                @as(*align(1) Vec16, @ptrCast(dst_bytes.ptr + i)).* = dv +% sv;
            }
            while (i < n) : (i += 1) dst_bytes[i] +%= src_bytes[i];
        },
    }
}

pub fn reduceAddTwoSlice(comptime dt: DType, a_bytes: []const u8, b_bytes: []const u8, dst_bytes: []u8) void {
    if (a_bytes.len < dt.elemBytes()) return;
    std.debug.assert(b_bytes.len >= a_bytes.len and dst_bytes.len >= a_bytes.len);
    switch (dt) {
        .f32 => {
            const a: [*]const f32 = @ptrCast(@alignCast(a_bytes.ptr));
            const b: [*]const f32 = @ptrCast(@alignCast(b_bytes.ptr));
            const d: [*]f32 = @ptrCast(@alignCast(dst_bytes.ptr));
            const n = a_bytes.len / 4;
            const Vec8 = @Vector(8, f32);
            var i: usize = 0;
            while (i + 8 <= n) : (i += 8) {
                const av = @as(*align(1) const Vec8, @ptrCast(a + i)).*;
                const bv = @as(*align(1) const Vec8, @ptrCast(b + i)).*;
                @as(*align(1) Vec8, @ptrCast(d + i)).* = av + bv;
            }
            while (i < n) : (i += 1) d[i] = a[i] + b[i];
        },
        .u32 => {
            const a: [*]const u32 = @ptrCast(@alignCast(a_bytes.ptr));
            const b: [*]const u32 = @ptrCast(@alignCast(b_bytes.ptr));
            const d: [*]u32 = @ptrCast(@alignCast(dst_bytes.ptr));
            const n = a_bytes.len / 4;
            const Vec8 = @Vector(8, u32);
            var i: usize = 0;
            while (i + 8 <= n) : (i += 8) {
                const av = @as(*align(1) const Vec8, @ptrCast(a + i)).*;
                const bv = @as(*align(1) const Vec8, @ptrCast(b + i)).*;
                @as(*align(1) Vec8, @ptrCast(d + i)).* = av +% bv;
            }
            while (i < n) : (i += 1) d[i] = a[i] +% b[i];
        },
        .bf16 => {
            const a: [*]const u16 = @ptrCast(@alignCast(a_bytes.ptr));
            const b: [*]const u16 = @ptrCast(@alignCast(b_bytes.ptr));
            const d: [*]u16 = @ptrCast(@alignCast(dst_bytes.ptr));
            c.ibv_shim_bf16_sum2(a, b, d, a_bytes.len / 2);
        },
        .f16 => {
            const a: [*]const f16 = @ptrCast(@alignCast(a_bytes.ptr));
            const b: [*]const f16 = @ptrCast(@alignCast(b_bytes.ptr));
            const d: [*]f16 = @ptrCast(@alignCast(dst_bytes.ptr));
            const n = a_bytes.len / 2;
            const V8h = @Vector(8, f16);
            const V8f = @Vector(8, f32);
            var i: usize = 0;
            while (i + 8 <= n) : (i += 8) {
                const av: V8f = @floatCast(@as(*align(1) const V8h, @ptrCast(a + i)).*);
                const bv: V8f = @floatCast(@as(*align(1) const V8h, @ptrCast(b + i)).*);
                @as(*align(1) V8h, @ptrCast(d + i)).* = @floatCast(av + bv);
            }
            while (i < n) : (i += 1) d[i] = @floatCast(@as(f32, a[i]) + @as(f32, b[i]));
        },
        .u8 => {
            const n = a_bytes.len;
            const Vec16 = @Vector(16, u8);
            var i: usize = 0;
            while (i + 16 <= n) : (i += 16) {
                const av = @as(*align(1) const Vec16, @ptrCast(a_bytes.ptr + i)).*;
                const bv = @as(*align(1) const Vec16, @ptrCast(b_bytes.ptr + i)).*;
                @as(*align(1) Vec16, @ptrCast(dst_bytes.ptr + i)).* = av +% bv;
            }
            while (i < n) : (i += 1) dst_bytes[i] = a_bytes[i] +% b_bytes[i];
        },
    }
}

/// Four-rank deterministic rank-ordered sum `(((p0 + p1) + p2) + p3)` in a single pass.
/// Safe when `dst_bytes` aliases any of `p0..p3` (loads all 4 inputs per lane before storing).
pub fn reduceSum4Slice(comptime dt: DType, p0: []const u8, p1: []const u8, p2: []const u8, p3: []const u8, dst_bytes: []u8) void {
    if (p0.len < dt.elemBytes()) return;
    std.debug.assert(p1.len >= p0.len and p2.len >= p0.len and p3.len >= p0.len and dst_bytes.len >= p0.len);
    switch (dt) {
        .bf16 => {
            const a: [*]const u16 = @ptrCast(@alignCast(p0.ptr));
            const b: [*]const u16 = @ptrCast(@alignCast(p1.ptr));
            const c0: [*]const u16 = @ptrCast(@alignCast(p2.ptr));
            const d0: [*]const u16 = @ptrCast(@alignCast(p3.ptr));
            const out: [*]u16 = @ptrCast(@alignCast(dst_bytes.ptr));
            c.ibv_shim_bf16_sum4(a, b, c0, d0, out, p0.len / 2);
        },
        .f32 => {
            const a: [*]const f32 = @ptrCast(@alignCast(p0.ptr));
            const b: [*]const f32 = @ptrCast(@alignCast(p1.ptr));
            const c0: [*]const f32 = @ptrCast(@alignCast(p2.ptr));
            const d0: [*]const f32 = @ptrCast(@alignCast(p3.ptr));
            const out: [*]f32 = @ptrCast(@alignCast(dst_bytes.ptr));
            const n = p0.len / 4;
            const Vec8 = @Vector(8, f32);
            var i: usize = 0;
            while (i + 8 <= n) : (i += 8) {
                const av = @as(*align(1) const Vec8, @ptrCast(a + i)).*;
                const bv = @as(*align(1) const Vec8, @ptrCast(b + i)).*;
                const cv = @as(*align(1) const Vec8, @ptrCast(c0 + i)).*;
                const dv = @as(*align(1) const Vec8, @ptrCast(d0 + i)).*;
                @as(*align(1) Vec8, @ptrCast(out + i)).* = ((av + bv) + cv) + dv;
            }
            while (i < n) : (i += 1) {
                out[i] = ((a[i] + b[i]) + c0[i]) + d0[i];
            }
        },
        .u32 => {
            const a: [*]const u32 = @ptrCast(@alignCast(p0.ptr));
            const b: [*]const u32 = @ptrCast(@alignCast(p1.ptr));
            const c0: [*]const u32 = @ptrCast(@alignCast(p2.ptr));
            const d0: [*]const u32 = @ptrCast(@alignCast(p3.ptr));
            const out: [*]u32 = @ptrCast(@alignCast(dst_bytes.ptr));
            const n = p0.len / 4;
            const Vec8 = @Vector(8, u32);
            var i: usize = 0;
            while (i + 8 <= n) : (i += 8) {
                const av = @as(*align(1) const Vec8, @ptrCast(a + i)).*;
                const bv = @as(*align(1) const Vec8, @ptrCast(b + i)).*;
                const cv = @as(*align(1) const Vec8, @ptrCast(c0 + i)).*;
                const dv = @as(*align(1) const Vec8, @ptrCast(d0 + i)).*;
                @as(*align(1) Vec8, @ptrCast(out + i)).* = ((av +% bv) +% cv) +% dv;
            }
            while (i < n) : (i += 1) out[i] = ((a[i] +% b[i]) +% c0[i]) +% d0[i];
        },
        .f16 => {
            const a: [*]const f16 = @ptrCast(@alignCast(p0.ptr));
            const b: [*]const f16 = @ptrCast(@alignCast(p1.ptr));
            const c0: [*]const f16 = @ptrCast(@alignCast(p2.ptr));
            const d0: [*]const f16 = @ptrCast(@alignCast(p3.ptr));
            const out: [*]f16 = @ptrCast(@alignCast(dst_bytes.ptr));
            const n = p0.len / 2;
            const V8h = @Vector(8, f16);
            const V8f = @Vector(8, f32);
            var i: usize = 0;
            while (i + 8 <= n) : (i += 8) {
                const ah = @as(*align(1) const V8h, @ptrCast(a + i)).*;
                const bh = @as(*align(1) const V8h, @ptrCast(b + i)).*;
                const ch = @as(*align(1) const V8h, @ptrCast(c0 + i)).*;
                const dh = @as(*align(1) const V8h, @ptrCast(d0 + i)).*;
                const ab: V8h = @floatCast(@as(V8f, @floatCast(ah)) + @as(V8f, @floatCast(bh)));
                const abc: V8h = @floatCast(@as(V8f, @floatCast(ab)) + @as(V8f, @floatCast(ch)));
                const res: V8h = @floatCast(@as(V8f, @floatCast(abc)) + @as(V8f, @floatCast(dh)));
                @as(*align(1) V8h, @ptrCast(out + i)).* = res;
            }
            while (i < n) : (i += 1) {
                const ab: f16 = @floatCast(@as(f32, a[i]) + @as(f32, b[i]));
                const abc: f16 = @floatCast(@as(f32, ab) + @as(f32, c0[i]));
                out[i] = @floatCast(@as(f32, abc) + @as(f32, d0[i]));
            }
        },
        .u8 => {
            const n = p0.len;
            const Vec16 = @Vector(16, u8);
            var i: usize = 0;
            while (i + 16 <= n) : (i += 16) {
                const av = @as(*align(1) const Vec16, @ptrCast(p0.ptr + i)).*;
                const bv = @as(*align(1) const Vec16, @ptrCast(p1.ptr + i)).*;
                const cv = @as(*align(1) const Vec16, @ptrCast(p2.ptr + i)).*;
                const dv = @as(*align(1) const Vec16, @ptrCast(p3.ptr + i)).*;
                @as(*align(1) Vec16, @ptrCast(dst_bytes.ptr + i)).* = ((av +% bv) +% cv) +% dv;
            }
            while (i < n) : (i += 1) {
                dst_bytes[i] = ((p0[i] +% p1[i]) +% p2[i]) +% p3[i];
            }
        },
    }
}
