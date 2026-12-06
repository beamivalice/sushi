//! MLX's random numbers on the engine: `RandomBits::eval_gpu` (mlx/backend/metal/primitives.cpp) over the compiled
//! `rbits` kernels, and the op chains of mlx/random.cpp above it (uniform from bits, Gumbel, categorical), composed op
//! for op so the bytes are MLX's for a key. Ported from MLX (MIT, see NOTICE).
//!
//! The engine keeps no key sequence and never asks MLX for a key or for bits: a draw takes the key it is given, and the
//! engine's own keys are `drawKey`, a pure function of a request's root and the position a draw predicts.

const std = @import("std");
const core = @import("core.zig");
const ops = @import("ops.zig");
const scan = @import("scan.zig");
const sort = @import("sort.zig");
const stock = @import("stock.zig");

const Tensor = core.Tensor;
const Dtype = core.Dtype;
const Error = core.Error;

fn scalar(comptime T: type, value: T, dtype: Dtype) Error!*Tensor {
    const v = value;
    return core.fromHost(std.mem.asBytes(&v), dtype, &.{});
}

fn bitsType(width: c_int) Error!Dtype {
    return switch (width) {
        4 => .uint32,
        2 => .uint16,
        1 => .uint8,
        else => error.TensorDtype,
    };
}

/// `random::bits`: `shape` of unsigned integers of `width` bytes from `k` (uint32 `[2]`).
pub fn bits(shape: []const c_int, width: c_int, k: *Tensor) Error!*Tensor {
    const dtype = try bitsType(width);
    if (k.dtype != .uint32 or k.ndim != 1 or k.shape[0] != 2) return error.TensorShape;
    const out = try core.fresh(dtype, shape);
    errdefer core.release(out);
    if (out.size() == 0) return out;
    const keys = try ops.contiguous(k);
    defer core.release(keys);
    const bytes_per_key: u64 = out.nbytes();
    const per_key = (bytes_per_key + 3) / 4;
    const half = per_key / 2;
    const odd = per_key % 2;
    const pipeline = try stock.kernel("rbitsc");
    const p = try core.pass();
    p.pipeline(pipeline);
    core.bind(p, keys, 0);
    core.bindOut(p, out, 1);
    p.constant(odd == 1, 2);
    p.constant(bytes_per_key, 3);
    core.dispatch(p, .{ .x = 1, .y = half + odd }, .{ .x = 1, .y = @min(half + odd, 256) });
    return out;
}

/// The key of the draw that predicts generated position `position` of a request whose root is `root` (its seed, or a
/// number the OS gave it). For one root the map from position to key is one-to-one: `x * odd` and `x + c` are
/// bijections of u64 and `mix`, splitmix64's finalizer, is one too. Two roots share a key only where
/// `mix(r1) + p1 * g == mix(r2) + p2 * g`, which for distinct roots and positions below 2^32 is a chance of about 2^-31.
pub fn drawKey(root: u64, position: u64) [2]u32 {
    const k = mix(mix(root ^ root_domain) +% position *% position_step);
    return .{ @truncate(k), @truncate(k >> 32) };
}

const root_domain: u64 = 0x5EED_D2A5_7DEC_0DE5;
const position_step: u64 = 0x9E37_79B9_7F4A_7C15;

var default_key_seq: std.atomic.Value(u64) = .init(0);

/// Returns a fresh Cooler-owned `[2]u32` key from the default global sequence when a caller omits `key`.
pub fn nextDefaultKey() Error!*Tensor {
    const seq = default_key_seq.fetchAdd(1, .monotonic);
    const k = drawKey(0, seq);
    return core.fromHost(std.mem.asBytes(&k), .uint32, &.{2});
}

fn mix(x: u64) u64 {
    var z = x;
    z = (z ^ (z >> 30)) *% 0xBF58_476D_1CE4_E5B9;
    z = (z ^ (z >> 27)) *% 0x94D0_49BB_1331_11EB;
    return z ^ (z >> 31);
}

fn fill(value: f32, dtype: Dtype) Error!*Tensor {
    const as_f32 = try scalar(f32, value, .float32);
    defer core.release(as_f32);
    return ops.astype(as_f32, dtype);
}

/// Validates that `t` broadcasts into `shape`; collapses single-element inputs to 0-D scalars for the flat path.
/// When `allow_scalar_rank_drop` is false (strict MLX parity for `randint`), rejects `t.ndim > shape.len` even for
/// size-1 bounds; `uniform` passes `true` to preserve the pre-existing `route_test.zig` `[1, 1] -> [4]` contract.
fn broadcastOperand(t: *Tensor, shape: []const c_int, allow_scalar_rank_drop: bool) Error!*Tensor {
    if (shape.len > core.max_dims) return error.TensorShape;
    var empty = false;
    for (shape) |d| {
        if (d < 0) return error.TensorShape;
        if (d == 0) empty = true;
    }
    if (!allow_scalar_rank_drop and shape.len < t.ndim) return error.TensorShape;
    if (t.size() == 1) {
        const s0 = if (t.ndim > 0) try ops.reshape(t, &.{}) else try core.share(t);
        if (!empty) return s0;
        defer core.release(s0);
        return ops.broadcastTo(s0, shape);
    }
    return ops.broadcastTo(t, shape);
}

/// The largest value below one in `dtype`, as a float32 scalar (`random::below_one`).
fn upperBound(dtype: Dtype) Error!*Tensor {
    return switch (dtype) {
        .float32 => scalar(f32, std.math.nextAfter(f32, 1.0, 0.0), .float32),
        .float16 => scalar(f32, @as(f16, @bitCast(@as(u16, 0x3BFF))), .float32),
        .bfloat16 => scalar(f32, @as(f32, @bitCast(@as(u32, 0x3F7F) << 16)), .float32),
        else => error.TensorDtype,
    };
}

/// `random::uniform`: values in `[low, high)` of `shape`, built from the bits as MLX builds them.
pub fn uniform(low: *Tensor, high: *Tensor, shape: []const c_int, dtype: Dtype, key: *Tensor) Error!*Tensor {
    const lo = try ops.astype(low, dtype);
    defer core.release(lo);
    const hi = try ops.astype(high, dtype);
    defer core.release(hi);
    const lo_b = try broadcastOperand(lo, shape, true);
    defer core.release(lo_b);
    const hi_b = try broadcastOperand(hi, shape, true);
    defer core.release(hi_b);
    const range_b = try ops.binary(.subtract, hi_b, lo_b);
    defer core.release(range_b);
    const upper = try upperBound(dtype);
    defer core.release(upper);
    const maxval = try scalar(f32, @floatFromInt(std.math.maxInt(u32)), .float32);
    defer core.release(maxval);
    const raw = try bits(shape, 4, key);
    defer core.release(raw);
    const raw_f32 = try ops.astype(raw, .float32);
    defer core.release(raw_f32);
    const unit = try ops.binary(.divide, raw_f32, maxval);
    defer core.release(unit);
    const capped = try ops.binary(.minimum, unit, upper);
    defer core.release(capped);
    const drawn = try ops.astype(capped, dtype);
    defer core.release(drawn);
    const scaled = try ops.binary(.multiply, range_b, drawn);
    defer core.release(scaled);
    return ops.binary(.add, scaled, lo_b);
}

/// `random::normal`: Gaussian draws `N(loc, scale^2)` of `shape` and float `dtype`, via Box-Muller over `bits`.
pub fn normal(shape: []const c_int, dtype: Dtype, loc: f32, scale: f32, key: *Tensor) Error!*Tensor {
    switch (dtype) {
        .float32, .float16, .bfloat16 => {},
        else => return core.refusing("random normal of a dtype other than f32, f16 and bf16", error.TensorDtype),
    }
    if (key.dtype != .uint32 or key.ndim != 1 or key.shape[0] != 2) return error.TensorShape;
    if (shape.len > core.max_dims) return error.TensorShape;
    var total: usize = 1;
    for (shape) |d| {
        if (d < 0) return error.TensorShape;
        total = std.math.mul(usize, total, @intCast(d)) catch return error.TensorShape;
    }
    if (total == 0) return core.fresh(dtype, shape);

    const total_c = std.math.cast(c_int, total) orelse return error.TensorShape;
    const pairs = (total + 1) / 2;
    const pairs_c: c_int = @intCast(pairs);
    const raw = try bits(&.{ 2, pairs_c }, 4, key);
    defer core.release(raw);

    const s0 = try ops.slice(raw, &.{ 0, 0 }, &.{ 1, pairs_c }, &.{ 1, 1 });
    defer core.release(s0);
    const r1 = try ops.reshape(s0, &.{pairs_c});
    defer core.release(r1);
    const s1 = try ops.slice(raw, &.{ 1, 0 }, &.{ 2, pairs_c }, &.{ 1, 1 });
    defer core.release(s1);
    const r2 = try ops.reshape(s1, &.{pairs_c});
    defer core.release(r2);

    const f1 = try ops.astype(r1, .float32);
    defer core.release(f1);
    const f2 = try ops.astype(r2, .float32);
    defer core.release(f2);

    // Map uint32 into u1 in (0, 1] via (u + 0.5) / 2^32 so log(u1) is strictly finite and <= 0.
    const half = try scalar(f32, 0.5, .float32);
    defer core.release(half);
    const inv_2p32 = try scalar(f32, 1.0 / 4294967296.0, .float32);
    defer core.release(inv_2p32);
    const f1_shifted = try ops.binary(.add, f1, half);
    defer core.release(f1_shifted);
    const u_rad = try ops.binary(.multiply, f1_shifted, inv_2p32);
    defer core.release(u_rad);
    const log_u1 = try ops.unary(.log, u_rad);
    defer core.release(log_u1);
    const neg_two = try scalar(f32, -2.0, .float32);
    defer core.release(neg_two);
    const rad_sq_raw = try ops.binary(.multiply, log_u1, neg_two);
    defer core.release(rad_sq_raw);
    const zero = try scalar(f32, 0.0, .float32);
    defer core.release(zero);
    const rad_sq = try ops.binary(.maximum, rad_sq_raw, zero);
    defer core.release(rad_sq);
    const rad = try ops.unary(.sqrt, rad_sq);
    defer core.release(rad);

    // Map uint32 into theta in [0, 2*pi).
    const two_pi_over_2p32 = try scalar(f32, @floatCast((2.0 * std.math.pi) / 4294967296.0), .float32);
    defer core.release(two_pi_over_2p32);
    const theta = try ops.binary(.multiply, f2, two_pi_over_2p32);
    defer core.release(theta);

    const cos_t = try stock.cos(theta);
    defer core.release(cos_t);
    const z0 = try ops.binary(.multiply, rad, cos_t);
    defer core.release(z0);

    const flat = if (total == 1)
        try core.share(z0)
    else blk: {
        const sin_t = try stock.sin(theta);
        defer core.release(sin_t);
        const z1 = try ops.binary(.multiply, rad, sin_t);
        defer core.release(z1);
        const joined = try ops.concatenate(&.{ z0, z1 }, 0);
        if (2 * pairs == total) break :blk joined;
        defer core.release(joined);
        break :blk try ops.slice(joined, &.{0}, &.{total_c}, &.{1});
    };
    defer core.release(flat);

    const scaled = if (scale != 1.0) blk: {
        const sc = try scalar(f32, scale, .float32);
        defer core.release(sc);
        break :blk try ops.binary(.multiply, flat, sc);
    } else try core.share(flat);
    defer core.release(scaled);

    const shifted = if (loc != 0.0) blk: {
        const lc = try scalar(f32, loc, .float32);
        defer core.release(lc);
        break :blk try ops.binary(.add, scaled, lc);
    } else try core.share(scaled);
    defer core.release(shifted);

    const typed = if (dtype == .float32) try core.share(shifted) else try ops.astype(shifted, dtype);
    defer core.release(typed);
    return ops.reshape(typed, shape);
}

/// `random::randint`: uniform integers in `[low, high)` of `shape` and integer/bool `dtype`, op-for-op with MLX.
pub fn randint(low: *Tensor, high: *Tensor, shape: []const c_int, dtype: Dtype, key: *Tensor) Error!*Tensor {
    switch (dtype) {
        .bool_, .uint8, .uint16, .uint32, .uint64, .int8, .int16, .int32, .int64 => {},
        else => return core.refusing("randint only accepts integer dtypes and bool", error.TensorDtype),
    }
    if (shape.len > core.max_dims or shape.len < low.ndim or shape.len < high.ndim) return error.TensorShape;
    const u = try uniform(low, high, shape, .float32, key);
    defer core.release(u);
    const fl = try ops.unary(.floor, u);
    defer core.release(fl);
    const out = try ops.astype(fl, dtype);
    defer core.release(out);

    const hi_dt: Dtype = if (high.dtype == .bool_) .int32 else high.dtype;
    const hi_src = if (high.dtype == .bool_) try ops.astype(high, .int32) else try core.share(high);
    defer core.release(hi_src);
    const one_i32 = try scalar(i32, 1, .int32);
    defer core.release(one_i32);
    const one = try ops.astype(one_i32, hi_dt);
    defer core.release(one);
    const hi_sub = try ops.binary(.subtract, hi_src, one);
    defer core.release(hi_sub);
    const hi_cast = try ops.astype(hi_sub, dtype);
    defer core.release(hi_cast);
    const hi_b = try broadcastOperand(hi_cast, shape, false);
    defer core.release(hi_b);

    const lo_cast = try ops.astype(low, dtype);
    defer core.release(lo_cast);
    const lo_b = try broadcastOperand(lo_cast, shape, false);
    defer core.release(lo_b);

    const clamped_hi = try ops.binary(.minimum, out, hi_b);
    defer core.release(clamped_hi);
    return ops.binary(.maximum, clamped_hi, lo_b);
}

fn uniformUnit(shape: []const c_int, dtype: Dtype, key: *Tensor) Error!*Tensor {
    const zero = try fill(0, dtype);
    defer core.release(zero);
    const one = try fill(1, dtype);
    defer core.release(one);
    return uniform(zero, one, shape, dtype, key);
}

/// `-log(-log(uniform))`.
fn gumbel(shape: []const c_int, key: *Tensor) Error!*Tensor {
    const u = try uniformUnit(shape, .float32, key);
    defer core.release(u);
    const a = try ops.unary(.log, u);
    defer core.release(a);
    const b = try ops.unary(.negative, a);
    defer core.release(b);
    const c = try ops.unary(.log, b);
    defer core.release(c);
    return ops.unary(.negative, c);
}

/// `random::categorical` over `axis`: one draw per row of the other axes. A single row is drawn by inverse CDF, as MLX
/// does; a block of rows by the Gumbel-max trick.
pub fn categorical(logits: *Tensor, axis_in: c_int, key: *Tensor) Error!*Tensor {
    if (logits.ndim == 0) return error.TensorShape;
    const axis = try core.resolveAxis(axis_in, logits.ndim);
    switch (logits.dtype) {
        .float16, .bfloat16, .float32 => {},
        else => return core.refusing("categorical over logits that are not floats", error.TensorDtype),
    }
    var rest: [core.max_dims]c_int = undefined;
    var n_rest: usize = 0;
    for (logits.dims(), 0..) |d, i| {
        if (i == axis) continue;
        rest[n_rest] = d;
        n_rest += 1;
    }
    const n: usize = @intCast(logits.shape[axis]);
    if (n > 0 and logits.size() == n and n_rest > 0) return inverseCdf(logits, rest[0..n_rest], key);

    const g = try gumbel(logits.dims(), key);
    defer core.release(g);
    const wide = try ops.astype(logits, .float32);
    defer core.release(wide);
    const noisy = try ops.binary(.add, g, wide);
    defer core.release(noisy);
    return ops.argmax(noisy, @intCast(axis), false);
}

/// `categorical_inverse_cdf`: `shape` draws from the one row `logits`.
fn inverseCdf(logits: *Tensor, shape: []const c_int, key: *Tensor) Error!*Tensor {
    const n: c_int = @intCast(logits.size());
    const flat = try ops.reshape(logits, &.{n});
    defer core.release(flat);
    const x = try ops.astype(flat, .float32);
    defer core.release(x);
    const m = try ops.reduce(.max, x, 0, false);
    defer core.release(m);
    const inf = try scalar(f32, std.math.inf(f32), .float32);
    defer core.release(inf);
    const ninf = try scalar(f32, -std.math.inf(f32), .float32);
    defer core.release(ninf);
    const pos = try ops.binary(.equal, m, inf);
    defer core.release(pos);
    const neg = try ops.binary(.equal, m, ninf);
    defer core.release(neg);
    const is_inf = try ops.binary(.logical_or, pos, neg);
    defer core.release(is_inf);

    const at_max = try ops.binary(.equal, x, m);
    defer core.release(at_max);
    const ties = try ops.astype(at_max, .float32);
    defer core.release(ties);
    const shifted = try ops.binary(.subtract, x, m);
    defer core.release(shifted);
    const ex = try ops.unary(.exp, shifted);
    defer core.release(ex);
    const w = try ops.where(is_inf, ties, ex);
    defer core.release(w);

    const cdf = try scan.cumsum(w, 0, false, false);
    defer core.release(cdf);
    const u = try uniformUnit(shape, .float32, key);
    defer core.release(u);
    const total = try ops.reduce(.sum, w, 0, false);
    defer core.release(total);
    const target = try ops.binary(.multiply, u, total);
    defer core.release(target);
    const below = try sort.searchSorted(cdf, target, true);
    defer core.release(below);
    const one = try scalar(u32, 1, .uint32);
    defer core.release(one);
    return ops.binary(.subtract, below, one);
}
