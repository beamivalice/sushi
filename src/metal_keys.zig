//! Shared Metal (and host) sortable uint32 key helpers for float32 values.
//! Canonicalizes `-0.0` to `+0.0` before bitwise encoding so signed zeros sort
//! identically, with an explicit NaN policy (`nan_high` maps every NaN to
//! `0xffffffffu` above `+inf`, matching ascending sort with NaN last).

const std = @import("std");

pub const NanPolicy = enum {
    /// Map every NaN (regardless of sign/payload) to `0xffffffffu`.
    nan_high,
    /// Caller has already sanitized NaNs (e.g. `sushi_draw_val` maps NaN to `-INFINITY`).
    preserve,
};

pub const HEADER =
    \\static inline uint sushi_float_key(float f) {
    \\  const uint u = as_type<uint>(f == 0.0f ? 0.0f : f);
    \\  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    \\}
    \\static inline uint sushi_float_key_nan_high(float f) {
    \\  return metal::isnan(f) ? 0xffffffffu : sushi_float_key(f);
    \\}
;

/// Host counterpart to `sushi_float_key` / `sushi_float_key_nan_high`.
pub fn floatKey(f: f32, comptime nan_policy: NanPolicy) u32 {
    if (nan_policy == .nan_high and std.math.isNan(f)) return 0xffff_ffff;
    const canon: f32 = if (f == 0.0) 0.0 else f;
    const u: u32 = @bitCast(canon);
    return if (u & 0x8000_0000 != 0) ~u else u | 0x8000_0000;
}
