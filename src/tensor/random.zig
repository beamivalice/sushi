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

/// `random::key`: a 2-word uint32 PRNG key from a 64-bit seed (high word first, matching MLX).
pub fn keyFromSeed(seed: u64) Error!*Tensor {
    const words = [2]u32{ @truncate(seed >> 32), @truncate(seed) };
    return core.fromHost(std.mem.sliceAsBytes(&words), .uint32, &.{2});
}

/// `random::normal`: Box-Muller Gaussian samples of `shape` and `dtype` with mean `loc` and stddev `scale`.
pub fn normal(shape: []const c_int, dtype: Dtype, loc: f32, scale: f32, k: *Tensor) Error!*Tensor {
    if (k.dtype != .uint32 or k.ndim != 1 or k.shape[0] != 2) return error.TensorShape;
    const raw_bytes = try core.readBytes(k);
    const words = std.mem.bytesAsSlice(u32, raw_bytes);
    const k1_words = [2]u32{ words[0] ^ 0x9E37_79B9, words[1] ^ 0x7F4A_7C15 };
    const k2_words = [2]u32{ words[0] ^ 0xBF58_476D, words[1] ^ 0x94D0_49BB };
    const k1 = try core.fromHost(std.mem.sliceAsBytes(&k1_words), .uint32, &.{2});
    defer core.release(k1);
    const k2 = try core.fromHost(std.mem.sliceAsBytes(&k2_words), .uint32, &.{2});
    defer core.release(k2);

    const eps = try scalar(f32, 1e-6, .float32);
    defer core.release(eps);
    const one = try scalar(f32, 1.0, .float32);
    defer core.release(one);
    const zero = try scalar(f32, 0.0, .float32);
    defer core.release(zero);
    const two_pi = try scalar(f32, 2.0 * std.math.pi, .float32);
    defer core.release(two_pi);

    const r_u = try uniform(eps, one, shape, .float32, k1);
    defer core.release(r_u);
    const theta_u = try uniform(zero, two_pi, shape, .float32, k2);
    defer core.release(theta_u);

    const ln_u1 = try ops.unary(.log, r_u);
    defer core.release(ln_u1);
    const neg2 = try scalar(f32, -2.0, .float32);
    defer core.release(neg2);
    const r2 = try ops.binary(.multiply, neg2, ln_u1);
    defer core.release(r2);
    const r = try ops.unary(.sqrt, r2);
    defer core.release(r);
    const c = try stock.cos(theta_u);
    defer core.release(c);
    var z = try ops.binary(.multiply, r, c);
    errdefer core.release(z);

    if (scale != 1.0) {
        const sc = try scalar(f32, scale, .float32);
        defer core.release(sc);
        const scaled = try ops.binary(.multiply, z, sc);
        core.release(z);
        z = scaled;
    }
    if (loc != 0.0) {
        const lc = try scalar(f32, loc, .float32);
        defer core.release(lc);
        const shifted = try ops.binary(.add, z, lc);
        core.release(z);
        z = shifted;
    }
    if (dtype == .float32) return z;
    const out = try ops.astype(z, dtype);
    core.release(z);
    return out;
}

fn broadcastBound(t: *Tensor, shape: []const c_int) Error!*Tensor {
    if (std.mem.eql(c_int, t.dims(), shape)) return core.share(t);
    if (t.ndim > shape.len and t.size() == 1) {
        const sc = try ops.reshape(t, &.{});
        defer core.release(sc);
        return ops.broadcastTo(sc, shape);
    }
    return ops.broadcastTo(t, shape);
}

/// `random::randint`: uniform integers in `[low, high)` of `shape` and integer `dtype`.
/// Uses exact 64-bit integer arithmetic (`u64` remainder over 64 random bits) so float32
/// rounding can never emit `high` (e.g. `lo = 1, hi = 2` or `lo = 100, hi = 101`).
pub fn randint(low: *Tensor, high: *Tensor, shape: []const c_int, dtype: Dtype, k: *Tensor) Error!*Tensor {
    switch (dtype) {
        .bool_, .uint8, .uint16, .uint32, .uint64, .int8, .int16, .int32, .int64 => {},
        else => return core.refusing("randint requires an integer or bool dtype", error.TensorDtype),
    }
    if (k.dtype != .uint32 or k.ndim != 1 or k.shape[0] != 2) return error.TensorShape;
    var total: usize = 1;
    for (shape) |d| {
        if (d < 0) return error.TensorShape;
        total = std.math.mul(usize, total, @intCast(d)) catch return error.TensorShape;
    }
    const work_dt: Dtype = if (dtype == .uint64) .uint64 else .int64;
    const lo = try ops.astype(low, work_dt);
    defer core.release(lo);
    const hi = try ops.astype(high, work_dt);
    defer core.release(hi);
    const lo_b = try broadcastBound(lo, shape);
    defer core.release(lo_b);
    const hi_b = try broadcastBound(hi, shape);
    defer core.release(hi_b);
    if (total == 0) return core.fresh(dtype, shape);

    const n_u32 = std.math.cast(c_int, std.math.mul(usize, total, 2) catch return error.TensorShape) orelse return error.TensorShape;
    const raw_u32 = try bits(&.{n_u32}, 4, k);
    defer core.release(raw_u32);
    const raw_u64_flat = try ops.reinterpret(raw_u32, .uint64);
    defer core.release(raw_u64_flat);
    const raw_u64 = try ops.reshape(raw_u64_flat, shape);
    defer core.release(raw_u64);

    const valid = try ops.binary(.greater, hi_b, lo_b);
    defer core.release(valid);
    const lo_u = if (work_dt == .uint64) try core.share(lo_b) else try ops.astype(lo_b, .uint64);
    defer core.release(lo_u);
    const hi_u = if (work_dt == .uint64) try core.share(hi_b) else try ops.astype(hi_b, .uint64);
    defer core.release(hi_u);
    const diff = try ops.binary(.subtract, hi_u, lo_u);
    defer core.release(diff);
    const one = try scalar(u64, 1, .uint64);
    defer core.release(one);
    const safe_range = try ops.where(valid, diff, one);
    defer core.release(safe_range);
    const offset = try ops.binary(.remainder, raw_u64, safe_range);
    defer core.release(offset);
    const sum_u = try ops.binary(.add, lo_u, offset);
    defer core.release(sum_u);
    const in_range = try ops.where(valid, sum_u, lo_u);
    defer core.release(in_range);
    if (dtype == .uint64) return core.share(in_range);
    const as_i64 = try ops.astype(in_range, .int64);
    if (dtype == .int64) return as_i64;
    defer core.release(as_i64);
    return ops.astype(as_i64, dtype);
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
    const range = try ops.binary(.subtract, hi, lo);
    defer core.release(range);
    if (!std.mem.eql(c_int, range.dims(), shape) and range.size() != 1) return error.TensorShape;
    const range_b = if (!std.mem.eql(c_int, range.dims(), shape) and range.ndim > 0) try ops.reshape(range, &.{}) else try core.share(range);
    defer core.release(range_b);
    const lo_b = if (!std.mem.eql(c_int, lo.dims(), shape) and lo.size() == 1 and lo.ndim > 0) try ops.reshape(lo, &.{}) else try core.share(lo);
    defer core.release(lo_b);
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
