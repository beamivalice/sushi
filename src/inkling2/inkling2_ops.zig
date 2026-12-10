//! Inkling-2 primitives on the GPU: every op of the CPU oracle (`inkling2_ref_ops.zig` /
//! `inkling2_ref_attn.zig`) as a graph of standard MLX ops over an `mlx.mlx_stream`, with the
//! same semantics, so the GPU forward only chains them. No custom Metal kernels yet.
//!
//! Primitive ↔ oracle correspondence:
//! - `shortConv`     ↔ `ref_ops.shortConv`: static causal depthwise conv + input, over sqrt(K+1).
//! - `dynamicConv`   ↔ `ref_ops.dynamicConv`: static per-channel + projected per-head taps, over sqrt(2K+1).
//! - `l2Clip`        ↔ `ref_ops.l2Clip` + `ref_attn.clipRow`: scale, clip, then tau.
//! - `depthAttend`   ↔ `ref_ops.depthAttend`.
//! - `softcapSwiGLU` ↔ `ref_ops.softcapSwiGLU`.
//! - `route`         ↔ `ref_ops.route`: sigmoid scores, biased top-k, unbiased renormalized weights.
//! - `attention`     ↔ `ref_attn.attendRows`: tau, clips, gamma-less v RMSNorm, rel bias,
//!   causal + window mask, sink as an extra softmax column, sigmoid gate; contiguous GQA.
//!
//! Ownership: every array a function returns is owned by the `Ops` it was built on (freed by
//! `ops.deinit`); the caller must not free them separately. Input arrays are borrowed.
const std = @import("std");
const mlx = @import("../mlx.zig");
const mlx_ops = @import("../mlx_ops.zig");
const metal_def = @import("../metal_def.zig");
const Ops = mlx_ops.Ops;
const Arr = mlx.mlx_array;
const ref_ops = @import("inkling2_ref_ops.zig");

/// One raw unary mlx-c op on the stream, result owned by `ops`.
fn un1(ops: *Ops, comptime f: fn (*Arr, Arr, mlx.mlx_stream) c_int, a: Arr) !Arr {
    const out = try ops.slot();
    try mlx.check(f(out, a, ops.s));
    return out.*;
}

/// One raw binary mlx-c op on the stream, result owned by `ops`.
fn un2(ops: *Ops, comptime f: fn (*Arr, Arr, Arr, mlx.mlx_stream) c_int, a: Arr, b: Arr) !Arr {
    const out = try ops.slot();
    try mlx.check(f(out, a, b, ops.s));
    return out.*;
}

pub const Error = error{ShapeMismatch};

/// A conv's output `[T, D]` and its new state (the window's last K-1 rows) `[K-1, D]`.
pub const ConvOut = struct { out: Arr, tail: Arr };

/// The conv window `[prev | x]` as `[1, K-1+T, D]`, with zeros where `prev` is null.
fn convWindow(ops: *Ops, x: Arr, prev: ?Arr, t: c_int, k: c_int, d: c_int) !Arr {
    const x3 = try ops.reshape(x, &.{ 1, t, d });
    const left: Arr = if (prev) |p| try ops.reshape(p, &.{ 1, k - 1, d }) else try ops.zeros(&.{ 1, k - 1, d }, .float32);
    return ops.concat(&.{ left, x3 }, 1);
}

/// The window's last K-1 rows as `[K-1, D]`.
fn convTail(ops: *Ops, win: Arr, t: c_int, k: c_int, d: c_int) !Arr {
    return ops.reshape(try ops.slice(win, 1, t, t + k - 1), &.{ k - 1, d });
}

/// Kernel Metal fusionado de bloques cortos (`1 <= t <= 16`, `prev != null`): `out [T, D]` y
/// `tail [K-1, D]` en un solo dispatch, con `x`, `w` y `prev` ya contiguos `.float32` y `D`/`K`/`T`
/// como template args. La fila r ve su propia ventana de `[prev | x]` (cola previa + filas
/// anteriores del bloque): `out[r,d] = (sum_{j<K} win[r+j,d]*w[d*K+j] + x[r,d]) * rsqrt(K+1)`;
/// `tail` son las últimas K-1 filas de la misma ventana.
const SHORTCONV_DECODE_SOURCE: [:0]const u8 =
    \\const int d = thread_position_in_grid.x;
    \\const float inv = rsqrt(float(K + 1));
    \\for (int r = 0; r < T; ++r) {
    \\  const float xr = x[size_t(r) * D + d];
    \\  float acc = xr * w[size_t(d) * K + (K - 1)];
    \\  #pragma clang loop unroll(full)
    \\  for (int j = 0; j < K - 1; ++j) {
    \\    const int wi = r + j;
    \\    acc += ((wi < K - 1) ? prev[size_t(wi) * D + d] : x[size_t(wi - (K - 1)) * D + d]) * w[size_t(d) * K + j];
    \\  }
    \\  out[size_t(r) * D + d] = (acc + xr) * inv;
    \\}
    \\#pragma clang loop unroll(full)
    \\for (int j = 0; j < K - 1; ++j) {
    \\  const int wi = T + j;
    \\  tail[size_t(j) * D + d] = (wi < K - 1) ? prev[size_t(wi) * D + d] : x[size_t(wi - (K - 1)) * D + d];
    \\}
;

var shortconv_decode_def = metal_def.Def{
    .name = "inkling2_shortconv_decode",
    .ins = &.{ "x", "w", "prev" },
    .outs = &.{ "out", "tail" },
    .source = SHORTCONV_DECODE_SOURCE,
};

/// `ref_ops.shortConv`: `out[t] = (sum_j win[t+j]*w[j] + x[t]) / sqrt(K+1)` over the window
/// `[prev | x]`, with `w` `[D, K]` (tap K-1 on the current row) — exactly a depthwise
/// cross-correlation `conv1d` over `[1, K-1+T, D]` with weight `[D, K, 1]`, groups = D.
pub fn shortConv(ops: *Ops, x: Arr, w: Arr, prev: ?Arr) !ConvOut {
    const xs = mlx.getShape(x);
    const ws = mlx.getShape(w);
    if (xs.len != 2 or ws.len != 2 or xs[1] != ws[0] or ws[1] < 1) return error.ShapeMismatch;
    const t: c_int = xs[0];
    const d: c_int = xs[1];
    const k: c_int = ws[1];
    if (prev) |p| {
        const ps = mlx.getShape(p);
        if (ps.len != 2 or ps[0] != k - 1 or ps[1] != d) return error.ShapeMismatch;
    }
    // Caso caliente (bloques cortos T <= 16): un dispatch fusionado para `out` y `tail`.
    if (t >= 1 and t <= 16 and k >= 2) {
        if (prev) |p| {
            const x32 = try ops.contiguous(try ops.cast(x, .float32));
            const w32 = try ops.contiguous(try ops.cast(w, .float32));
            const p32 = try ops.contiguous(try ops.cast(p, .float32));
            // `metal_def.launch` is an `mlx_fast_metal_kernel` node of the lazy graph: MLX schedules
            // its inputs first, so no eval (a GPU->CPU barrier per call) is needed here.
            const shape_out = [_]c_int{ t, d };
            const shape_tail = [_]c_int{ k - 1, d };
            const ints = [_]metal_def.Tmpl{
                .{ .name = "D", .v = d },
                .{ .name = "K", .v = k },
                .{ .name = "T", .v = t },
            };
            var result: [2]Arr = undefined;
            try metal_def.launch(
                ops.s,
                &shortconv_decode_def,
                &.{ x32, w32, p32 },
                &.{
                    .{ .shape = &shape_out, .dt = .float32 },
                    .{ .shape = &shape_tail, .dt = .float32 },
                },
                .{ @intCast(d), 1, 1 },
                .{ @min(@as(usize, @intCast(d)), 256), 1, 1 },
                &ints,
                &.{},
                &result,
            );
            return .{ .out = try ops.own(result[0]), .tail = try ops.own(result[1]) };
        }
    }
    const x3 = try ops.reshape(x, &.{ 1, t, d });
    const win = try convWindow(ops, x, prev, t, k, d);
    const w3 = try ops.reshape(w, &.{ d, k, 1 });
    const y = try ops.conv(win, w3, d);
    const inv = 1.0 / @sqrt(@as(f32, @floatFromInt(k + 1)));
    const summed = try ops.binary(.add, y, x3);
    const scaled = try ops.binary(.mul, summed, try ops.scalar(inv, .float32));
    const out = try ops.reshape(scaled, &.{ t, d });
    const tail = try convTail(ops, win, t, k, d);
    return .{ .out = out, .tail = tail };
}

/// `ref_ops.dynamicConv`: each head's kernel is its static one (`static_w` `[K, D]`, per channel)
/// plus `taps` `[T, heads, K]` (per head), over `sqrt(2K+1)`: tap `lag` weighs window row
/// `t + K-1-lag`, so `out[t] = (sum_lag win[t+K-1-lag]*(static[lag] + taps[t,·,lag]) + x[t]) * inv`.
pub fn dynamicConv(ops: *Ops, x: Arr, heads: c_int, taps: Arr, static_w: Arr, prev: ?Arr) !ConvOut {
    const xs = mlx.getShape(x);
    const ts = mlx.getShape(taps);
    const ws = mlx.getShape(static_w);
    if (xs.len != 2 or ts.len != 3 or ws.len != 2) return error.ShapeMismatch;
    const t: c_int = xs[0];
    const d: c_int = xs[1];
    const k: c_int = ws[0];
    if (heads < 1 or @rem(d, heads) != 0 or k < 1 or ts[1] != heads or ts[2] != k or ws[1] != d) return error.ShapeMismatch;
    if (prev) |p| {
        const ps = mlx.getShape(p);
        if (ps.len != 2 or ps[0] != k - 1 or ps[1] != d) return error.ShapeMismatch;
    }
    const hw: c_int = @divExact(d, heads);
    const x3 = try ops.reshape(x, &.{ 1, t, d });
    const win = try convWindow(ops, x, prev, t, k, d);
    const inv = 1.0 / @sqrt(@as(f32, @floatFromInt(2 * k + 1)));
    var acc = try ops.zeros(&.{ 1, t, heads, hw }, .float32);
    for (0..@as(usize, @intCast(k))) |lag_i| {
        const lag: c_int = @intCast(lag_i);
        const wlag = try ops.reshape(try ops.slice(win, 1, k - 1 - lag, k - 1 - lag + t), &.{ 1, t, heads, hw });
        const tlag = try ops.reshape(try ops.slice(taps, 2, lag, lag + 1), &.{ 1, t, heads, 1 });
        const slag = try ops.reshape(try ops.slice(static_w, 0, lag, lag + 1), &.{ 1, 1, heads, hw });
        const piece = try ops.binary(.mul, wlag, try ops.binary(.add, tlag, slag));
        acc = try ops.binary(.add, acc, piece);
    }
    const y = try ops.reshape(acc, &.{ 1, t, d });
    const summed = try ops.binary(.add, y, x3);
    const scaled = try ops.binary(.mul, summed, try ops.scalar(inv, .float32));
    const out = try ops.reshape(scaled, &.{ t, d });
    const tail = try convTail(ops, win, t, k, d);
    return .{ .out = out, .tail = tail };
}

// ---------------------------------------------------------------------------------------------
// Tests: GPU output vs the CPU oracle, absolute tolerance 1e-4.
// ---------------------------------------------------------------------------------------------

const testing = std.testing;

fn gpuRand(a: std.mem.Allocator, n: usize, seed: u64) ![]f32 {
    var prng = std.Random.DefaultPrng.init(seed);
    const buf = try a.alloc(f32, n);
    for (buf) |*v| v.* = @floatCast(prng.random().floatNorm(f64));
    return buf;
}

fn expectClose(want: []const f32, got: []const f32) !void {
    try testing.expectEqual(want.len, got.len);
    for (want, got) |w, g| try testing.expectApproxEqAbs(w, g, 1e-4);
}

fn f32Data(v: []const f32, shape: []const c_int) !Arr {
    return try mlx.newData(v.ptr, shape, .float32);
}

test "inkling2_ops: shortConv matches ref_ops, whole and split in two calls with prev" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const a = testing.allocator;
    var ops = Ops{ .s = s };
    defer ops.deinit();
    const t: usize = 6;
    const d: usize = 3;
    const k: usize = 4;
    const x = try gpuRand(a, t * d, 11);
    defer a.free(x);
    const w = try gpuRand(a, d * k, 12);
    defer a.free(w);
    const prev = try gpuRand(a, (k - 1) * d, 13);
    defer a.free(prev);
    const ref_out = try a.alloc(f32, t * d);
    defer a.free(ref_out);
    const ref_tail = try a.alloc(f32, (k - 1) * d);
    defer a.free(ref_tail);
    try ref_ops.shortConv(x, t, d, w, k, prev, ref_out, ref_tail);
    const xh = try f32Data(x, &.{ @intCast(t), @intCast(d) });
    defer _ = mlx.mlx_array_free(xh);
    const wh = try f32Data(w, &.{ @intCast(d), @intCast(k) });
    defer _ = mlx.mlx_array_free(wh);
    const ph = try f32Data(prev, &.{ @intCast(k - 1), @intCast(d) });
    defer _ = mlx.mlx_array_free(ph);
    const r = try shortConv(&ops, xh, wh, ph);
    try mlx.check(mlx.mlx_array_eval(r.out));
    try mlx.check(mlx.mlx_array_eval(r.tail));
    try expectClose(ref_out, (mlx.mlx_array_data_float32(r.out) orelse return error.HostRead)[0 .. t * d]);
    try expectClose(ref_tail, (mlx.mlx_array_data_float32(r.tail) orelse return error.HostRead)[0 .. (k - 1) * d]);
    // Split in two calls over the same prev=null sequence: the second call's prev is the
    // first call's tail, and the halves must equal one whole prev=null call.
    const ref_null = try a.alloc(f32, t * d);
    defer a.free(ref_null);
    const ref_null_tail = try a.alloc(f32, (k - 1) * d);
    defer a.free(ref_null_tail);
    try ref_ops.shortConv(x, t, d, w, k, null, ref_null, ref_null_tail);
    const split: usize = 2;
    const x1h = try f32Data(x[0 .. split * d], &.{ @intCast(split), @intCast(d) });
    defer _ = mlx.mlx_array_free(x1h);
    const r1 = try shortConv(&ops, x1h, wh, null);
    try mlx.check(mlx.mlx_array_eval(r1.out));
    try mlx.check(mlx.mlx_array_eval(r1.tail));
    const x2h = try f32Data(x[split * d ..], &.{ @intCast(t - split), @intCast(d) });
    defer _ = mlx.mlx_array_free(x2h);
    const r2 = try shortConv(&ops, x2h, wh, r1.tail);
    try mlx.check(mlx.mlx_array_eval(r2.out));
    try mlx.check(mlx.mlx_array_eval(r2.tail));
    try expectClose(ref_null[0 .. split * d], (mlx.mlx_array_data_float32(r1.out) orelse return error.HostRead)[0 .. split * d]);
    try expectClose(ref_null[split * d ..], (mlx.mlx_array_data_float32(r2.out) orelse return error.HostRead)[0 .. (t - split) * d]);
    try expectClose(ref_null_tail, (mlx.mlx_array_data_float32(r2.tail) orelse return error.HostRead)[0 .. (k - 1) * d]);
}

test "inkling2_ops: shortConv block kernel T=2,5,8,16 with prev matches ref_ops" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const a = testing.allocator;
    var ops = Ops{ .s = s };
    defer ops.deinit();
    const d: usize = 128;
    const k: usize = 4;
    const w = try gpuRand(a, d * k, 201);
    defer a.free(w);
    const prev = try gpuRand(a, (k - 1) * d, 202);
    defer a.free(prev);
    const wh = try f32Data(w, &.{ @intCast(d), @intCast(k) });
    defer _ = mlx.mlx_array_free(wh);
    const ph = try f32Data(prev, &.{ @intCast(k - 1), @intCast(d) });
    defer _ = mlx.mlx_array_free(ph);
    for ([_]usize{ 2, 5, 8, 16 }) |t| {
        const x = try gpuRand(a, t * d, 300 + t);
        defer a.free(x);
        const ref_out = try a.alloc(f32, t * d);
        defer a.free(ref_out);
        const ref_tail = try a.alloc(f32, (k - 1) * d);
        defer a.free(ref_tail);
        try ref_ops.shortConv(x, t, d, w, k, prev, ref_out, ref_tail);
        const xh = try f32Data(x, &.{ @intCast(t), @intCast(d) });
        defer _ = mlx.mlx_array_free(xh);
        const r = try shortConv(&ops, xh, wh, ph);
        try mlx.check(mlx.mlx_array_eval(r.out));
        try mlx.check(mlx.mlx_array_eval(r.tail));
        try expectClose(ref_out, (mlx.mlx_array_data_float32(r.out) orelse return error.HostRead)[0 .. t * d]);
        try expectClose(ref_tail, (mlx.mlx_array_data_float32(r.tail) orelse return error.HostRead)[0 .. (k - 1) * d]);
    }
}

test "inkling2_ops: shortConv decode T=1 with prev matches ref_ops, w f32 and bf16" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const a = testing.allocator;
    var ops = Ops{ .s = s };
    defer ops.deinit();
    const d: usize = 1024;
    const k: usize = 4;
    const x = try gpuRand(a, d, 61);
    defer a.free(x);
    const w = try gpuRand(a, d * k, 62);
    defer a.free(w);
    const prev = try gpuRand(a, (k - 1) * d, 63);
    defer a.free(prev);
    const ref_out = try a.alloc(f32, d);
    defer a.free(ref_out);
    const ref_tail = try a.alloc(f32, (k - 1) * d);
    defer a.free(ref_tail);
    const xh = try f32Data(x, &.{ 1, @intCast(d) });
    defer _ = mlx.mlx_array_free(xh);
    const ph = try f32Data(prev, &.{ @intCast(k - 1), @intCast(d) });
    defer _ = mlx.mlx_array_free(ph);
    // w f32: kernel y oráculo sobre los mismos pesos.
    try ref_ops.shortConv(x, 1, d, w, k, prev, ref_out, ref_tail);
    const wf = try f32Data(w, &.{ @intCast(d), @intCast(k) });
    defer _ = mlx.mlx_array_free(wf);
    const r = try shortConv(&ops, xh, wf, ph);
    try mlx.check(mlx.mlx_array_eval(r.out));
    try mlx.check(mlx.mlx_array_eval(r.tail));
    try expectClose(ref_out, (mlx.mlx_array_data_float32(r.out) orelse return error.HostRead)[0..d]);
    try expectClose(ref_tail, (mlx.mlx_array_data_float32(r.tail) orelse return error.HostRead)[0 .. (k - 1) * d]);
    // w bf16: lo convierte MLX mismo (`cast`), y el oráculo corre sobre los pesos exactos que
    // ve el kernel (la lectura bf16 -> f32 en GPU), así la comparación aísla la aritmética.
    const wf2 = try f32Data(w, &.{ @intCast(d), @intCast(k) });
    defer _ = mlx.mlx_array_free(wf2);
    const wb = try ops.cast(wf2, .bfloat16);
    const w_back = try a.alloc(f32, d * k);
    defer a.free(w_back);
    const w32b = try ops.cast(wb, .float32);
    try mlx.check(mlx.mlx_array_eval(w32b));
    @memcpy(w_back, (mlx.mlx_array_data_float32(w32b) orelse return error.HostRead)[0 .. d * k]);
    try ref_ops.shortConv(x, 1, d, w_back, k, prev, ref_out, ref_tail);
    const r2 = try shortConv(&ops, xh, wb, ph);
    try mlx.check(mlx.mlx_array_eval(r2.out));
    try mlx.check(mlx.mlx_array_eval(r2.tail));
    try expectClose(ref_out, (mlx.mlx_array_data_float32(r2.out) orelse return error.HostRead)[0..d]);
    try expectClose(ref_tail, (mlx.mlx_array_data_float32(r2.tail) orelse return error.HostRead)[0 .. (k - 1) * d]);
}

test "inkling2_ops: dynamicConv matches ref_ops, whole and split in two calls with prev" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const a = testing.allocator;
    var ops = Ops{ .s = s };
    defer ops.deinit();
    const t: usize = 5;
    const d: usize = 4;
    const heads: usize = 2;
    const k: usize = 3;
    const x = try gpuRand(a, t * d, 21);
    defer a.free(x);
    const taps = try gpuRand(a, t * heads * k, 22);
    defer a.free(taps);
    const static_w = try gpuRand(a, k * d, 23);
    defer a.free(static_w);
    const prev = try gpuRand(a, (k - 1) * d, 24);
    defer a.free(prev);
    const ref_out = try a.alloc(f32, t * d);
    defer a.free(ref_out);
    const ref_tail = try a.alloc(f32, (k - 1) * d);
    defer a.free(ref_tail);
    try ref_ops.dynamicConv(x, t, d, heads, taps, static_w, k, prev, ref_out, ref_tail);
    const xh = try f32Data(x, &.{ @intCast(t), @intCast(d) });
    defer _ = mlx.mlx_array_free(xh);
    const th = try f32Data(taps, &.{ @intCast(t), @intCast(heads), @intCast(k) });
    defer _ = mlx.mlx_array_free(th);
    const sh = try f32Data(static_w, &.{ @intCast(k), @intCast(d) });
    defer _ = mlx.mlx_array_free(sh);
    const ph = try f32Data(prev, &.{ @intCast(k - 1), @intCast(d) });
    defer _ = mlx.mlx_array_free(ph);
    const r = try dynamicConv(&ops, xh, @intCast(heads), th, sh, ph);
    try mlx.check(mlx.mlx_array_eval(r.out));
    try mlx.check(mlx.mlx_array_eval(r.tail));
    try expectClose(ref_out, (mlx.mlx_array_data_float32(r.out) orelse return error.HostRead)[0 .. t * d]);
    try expectClose(ref_tail, (mlx.mlx_array_data_float32(r.tail) orelse return error.HostRead)[0 .. (k - 1) * d]);
    // Split in two calls over prev=null: the second call's prev is the first call's tail.
    const ref_null = try a.alloc(f32, t * d);
    defer a.free(ref_null);
    const ref_null_tail = try a.alloc(f32, (k - 1) * d);
    defer a.free(ref_null_tail);
    try ref_ops.dynamicConv(x, t, d, heads, taps, static_w, k, null, ref_null, ref_null_tail);
    const split: usize = 2;
    const x1h = try f32Data(x[0 .. split * d], &.{ @intCast(split), @intCast(d) });
    defer _ = mlx.mlx_array_free(x1h);
    const t1h = try f32Data(taps[0 .. split * heads * k], &.{ @intCast(split), @intCast(heads), @intCast(k) });
    defer _ = mlx.mlx_array_free(t1h);
    const r1 = try dynamicConv(&ops, x1h, @intCast(heads), t1h, sh, null);
    try mlx.check(mlx.mlx_array_eval(r1.out));
    try mlx.check(mlx.mlx_array_eval(r1.tail));
    const x2h = try f32Data(x[split * d ..], &.{ @intCast(t - split), @intCast(d) });
    defer _ = mlx.mlx_array_free(x2h);
    const t2h = try f32Data(taps[split * heads * k ..], &.{ @intCast(t - split), @intCast(heads), @intCast(k) });
    defer _ = mlx.mlx_array_free(t2h);
    const r2 = try dynamicConv(&ops, x2h, @intCast(heads), t2h, sh, r1.tail);
    try mlx.check(mlx.mlx_array_eval(r2.out));
    try mlx.check(mlx.mlx_array_eval(r2.tail));
    try expectClose(ref_null[0 .. split * d], (mlx.mlx_array_data_float32(r1.out) orelse return error.HostRead)[0 .. split * d]);
    try expectClose(ref_null[split * d ..], (mlx.mlx_array_data_float32(r2.out) orelse return error.HostRead)[0 .. (t - split) * d]);
    try expectClose(ref_null_tail, (mlx.mlx_array_data_float32(r2.tail) orelse return error.HostRead)[0 .. (k - 1) * d]);
}

/// `ref_ops.l2Clip` + `ref_attn.clipRow`: `v = x * scale` (scale `[heads*d]`, null = x), then each
/// `(token, head)` row of `d` is scaled by `min(threshold / (sqrt(sum(v^2)) + 1e-6), 1)`, then by
/// `tau[token]` (`[T]`, null = 1). `x` is `[T, heads, d]`; the result keeps that shape.
pub fn l2Clip(ops: *Ops, x: Arr, scale: ?Arr, threshold: f32, tau: ?Arr) !Arr {
    const xs = mlx.getShape(x);
    if (xs.len != 3) return error.ShapeMismatch;
    const t: usize = @intCast(xs[0]);
    const heads: usize = @intCast(xs[1]);
    const d: usize = @intCast(xs[2]);
    if (t == 0 or heads == 0 or d == 0) return error.ShapeMismatch;
    if (scale) |sc| {
        const ss = mlx.getShape(sc);
        if (ss.len != 1 or ss[0] != @as(c_int, @intCast(heads * d))) return error.ShapeMismatch;
    }
    if (tau) |tu| {
        const ts = mlx.getShape(tu);
        if (ts.len != 1 or ts[0] != @as(c_int, @intCast(t))) return error.ShapeMismatch;
    }
    var v = x;
    if (scale) |sc| v = try ops.binary(.mul, v, try ops.reshape(sc, &.{ 1, @intCast(heads), @intCast(d) }));
    const sq = try ops.binary(.mul, v, v);
    const ss = try ops.reduce(sq, 2, false, true);
    const norm = try un1(ops, mlx.mlx_sqrt, ss);
    const eps = try ops.scalar(1e-6, .float32);
    const denom = try ops.binary(.add, norm, eps);
    const thr = try ops.scalar(threshold, .float32);
    const ratio = try ops.binary(.div, thr, denom);
    const clipped = try ops.binary(.mul, v, try ops.binary(.min, ratio, try ops.scalar(1.0, .float32)));
    if (tau) |tu| return ops.binary(.mul, clipped, try ops.reshape(tu, &.{ @intCast(t), 1, 1 }));
    return clipped;
}

test "inkling2_ops: l2Clip matches ref_ops.l2Clip per (token, head) row, with scale and with tau" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const a = testing.allocator;
    var ops = Ops{ .s = s };
    defer ops.deinit();
    const t: usize = 2;
    const heads: usize = 3;
    const d: usize = 4;
    const x = try gpuRand(a, t * heads * d, 31);
    defer a.free(x);
    const sc = try gpuRand(a, heads * d, 32);
    defer a.free(sc);
    const tau = try gpuRand(a, t, 33);
    defer a.free(tau);
    const xh = try f32Data(x, &.{ @intCast(t), @intCast(heads), @intCast(d) });
    defer _ = mlx.mlx_array_free(xh);
    const sh = try f32Data(sc, &.{@intCast(heads * d)});
    defer _ = mlx.mlx_array_free(sh);
    const th = try f32Data(tau, &.{@intCast(t)});
    defer _ = mlx.mlx_array_free(th);
    const threshold: f32 = 2.0;
    // Without scale, without tau.
    const r0 = try l2Clip(&ops, xh, null, threshold, null);
    try mlx.check(mlx.mlx_array_eval(r0));
    const ref0 = try a.alloc(f32, t * heads * d);
    defer a.free(ref0);
    @memcpy(ref0, x);
    for (0..t * heads) |row| try ref_ops.l2Clip(ref0[row * d ..][0..d], d, null, threshold);
    try expectClose(ref0, (mlx.mlx_array_data_float32(r0) orelse return error.HostRead)[0 .. t * heads * d]);
    // With scale and tau: ref clips each row with its head's scale slice, then tau per token.
    const r1 = try l2Clip(&ops, xh, sh, threshold, th);
    try mlx.check(mlx.mlx_array_eval(r1));
    const ref1 = try a.alloc(f32, t * heads * d);
    defer a.free(ref1);
    @memcpy(ref1, x);
    for (0..t) |ti| for (0..heads) |h| {
        const row = ref1[(ti * heads + h) * d ..][0..d];
        try ref_ops.l2Clip(row, d, sc[h * d ..][0..d], threshold);
        for (0..d) |i| row[i] = row[i] * tau[ti];
    };
    try expectClose(ref1, (mlx.mlx_array_data_float32(r1) orelse return error.HostRead)[0 .. t * heads * d]);
}

/// `ref_ops.depthAttend`: the sources `[N]` each `[T, H]` (the addend, when given, joins the LAST
/// source), `query` `[H]`; per token the sources get logits `(x·q)*H^-1/2 * rsqrt(mean(x^2)+1e-6)`,
/// a softmax over sources mixes them, and `normalize_values` scales each mixed source by its own
/// `rsqrt(mean(x^2)+1e-6)`. Result `[T, H]`.
pub fn depthAttend(ops: *Ops, sources: []const Arr, addend: ?Arr, query: Arr, normalize_values: bool) !Arr {
    if (sources.len == 0 or sources.len > 64) return error.ShapeMismatch;
    const first = mlx.getShape(sources[0]);
    if (first.len != 2) return error.ShapeMismatch;
    const t: c_int = first[0];
    const h: c_int = first[1];
    for (sources) |src| {
        const ss = mlx.getShape(src);
        if (ss.len != 2 or ss[0] != t or ss[1] != h) return error.ShapeMismatch;
    }
    if (addend) |ad| {
        const as = mlx.getShape(ad);
        if (as.len != 2 or as[0] != t or as[1] != h) return error.ShapeMismatch;
    }
    const qs = mlx.getShape(query);
    if (qs.len != 1 or qs[0] != h) return error.ShapeMismatch;
    if (t >= 1 and t <= 16) return depthAttendDecode(ops, sources, addend, query, normalize_values);
    return depthAttendOps(ops, sources, addend, query, normalize_values);
}

/// Kernel Metal fusionado de bloques cortos (`1 <= T <= 16`): las N fuentes `[N, T, H]` (el addend
/// ya sumado en la última), la query `[H]` y `normalize_values` como template; un threadgroup por
/// fila calcula los logits por fuente, el softmax sobre las N fuentes y la mezcla — `out [T, H]`.
/// Un threadgroup de 128 threads recorre H con estride y reduce en threadgroup memory; las filas
/// son independientes (la mezcla es por token, no entre filas).
const DEPTHATTEND_DECODE_SOURCE: [:0]const u8 =
    \\const int tid = thread_position_in_threadgroup.x;
    \\const int row = threadgroup_position_in_grid.x;
    \\threadgroup float rd[256];
    \\threadgroup float lg[N];
    \\threadgroup float st[N];
    \\threadgroup float wt[N];
    \\const float qsc = rsqrt(float(H));
    \\const size_t base = size_t(row) * H;
    \\for (int n = 0; n < N; ++n) {
    \\  float d = 0.0f;
    \\  float s = 0.0f;
    \\  for (int i = tid; i < H; i += 128) {
    \\    const float x = all[(size_t(n) * T + row) * H + i];
    \\    d += x * q[i];
    \\    s += x * x;
    \\  }
    \\  rd[tid] = d;
    \\  rd[128 + tid] = s;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  #pragma clang loop unroll(full)
    \\  for (int stp = 64; stp > 0; stp >>= 1) {
    \\    if (tid < stp) {
    \\      rd[tid] += rd[tid + stp];
    \\      rd[128 + tid] += rd[128 + tid + stp];
    \\    }
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\  if (tid == 0) {
    \\    const float stat = rsqrt(rd[128] / float(H) + 1e-6f);
    \\    st[n] = stat;
    \\    lg[n] = rd[0] * qsc * stat;
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\}
    \\if (tid == 0) {
    \\  float top = lg[0];
    \\  for (int n = 1; n < N; ++n) top = max(top, lg[n]);
    \\  float tot = 0.0f;
    \\  for (int n = 0; n < N; ++n) {
    \\    lg[n] = exp(lg[n] - top);
    \\    tot += lg[n];
    \\  }
    \\  for (int n = 0; n < N; ++n) {
    \\    const float w = lg[n] / tot;
    \\    wt[n] = (NORM != 0) ? w * st[n] : w;
    \\  }
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\for (int i = tid; i < H; i += 128) {
    \\  float a = 0.0f;
    \\  for (int n = 0; n < N; ++n) a += wt[n] * all[(size_t(n) * T + row) * H + i];
    \\  out[base + i] = a;
    \\}
;

var depthattend_decode_def = metal_def.Def{
    .name = "inkling2_depthattend_decode",
    .ins = &.{ "all", "q" },
    .outs = &.{ "out" },
    .source = DEPTHATTEND_DECODE_SOURCE,
};

fn depthAttendDecode(ops: *Ops, sources: []const Arr, addend: ?Arr, query: Arr, normalize_values: bool) !Arr {
    var srcs: [64]Arr = undefined;
    for (sources, 0..) |src, i| srcs[i] = src;
    if (addend) |ad| srcs[sources.len - 1] = try ops.binary(.add, srcs[sources.len - 1], ad);
    // Cada fuente es `[T, H]`: apiladas como `[1, T, H]` y concatenadas por el eje 0 dan el
    // `[N, T, H]` del kernel (una fila por threadgroup).
    const all32 = try packSources(ops, srcs[0..sources.len]);
    return depthAttendPacked(ops, all32, query, normalize_values);
}

/// The sources `[T, H]` each stacked as the `[N, T, H]` f32 block the decode kernel reads. Sources that stay the same
/// across calls (the loop's message bank) are packed once and passed to `depthAttendPacked`.
pub fn packSources(ops: *Ops, sources: []const Arr) !Arr {
    const first = mlx.getShape(sources[0]);
    var stack: [64]Arr = undefined;
    for (sources, 0..) |src, i| stack[i] = try ops.reshape(src, &.{ 1, first[0], first[1] });
    const all = if (sources.len == 1) stack[0] else try ops.concat(stack[0..sources.len], 0);
    return ops.contiguous(try ops.cast(all, .float32));
}

/// `depthAttend` (no addend, `1 <= T <= 16`) over sources already packed by `packSources`: `[T, H]`.
pub fn depthAttendPacked(ops: *Ops, all32: Arr, query: Arr, normalize_values: bool) !Arr {
    const sh = mlx.getShape(all32);
    if (sh.len != 3 or sh[1] < 1 or sh[1] > 16) return error.ShapeMismatch;
    const n_src = sh[0];
    const t = sh[1];
    const h = sh[2];
    const q32 = try ops.contiguous(try ops.cast(query, .float32));
    const shape_out = [_]c_int{ t, h };
    const ints = [_]metal_def.Tmpl{
        .{ .name = "N", .v = @intCast(n_src) },
        .{ .name = "H", .v = h },
        .{ .name = "NORM", .v = if (normalize_values) 1 else 0 },
        .{ .name = "T", .v = t },
    };
    var result: [1]Arr = undefined;
    try metal_def.launch(
        ops.s,
        &depthattend_decode_def,
        &.{ all32, q32 },
        &.{.{ .shape = &shape_out, .dt = .float32 }},
        // El `grid` de MLX es en HILOS (dispatch_threads), no en threadgroups: T grupos de 128.
        .{ @as(usize, @intCast(t)) * 128, 1, 1 },
        .{ 128, 1, 1 },
        &ints,
        &.{},
        &result,
    );
    return ops.own(result[0]);
}

/// La ruta de ops MLX de `depthAttend` (cualquier T), ya validadas las formas.
fn depthAttendOps(ops: *Ops, sources: []const Arr, addend: ?Arr, query: Arr, normalize_values: bool) !Arr {
    const first = mlx.getShape(sources[0]);
    const t: c_int = first[0];
    const h: c_int = first[1];
    var srcs: [64]Arr = undefined;
    for (sources, 0..) |src, n| srcs[n] = src;
    if (addend) |ad| srcs[sources.len - 1] = try ops.binary(.add, srcs[sources.len - 1], ad);
    var stack: [64]Arr = undefined;
    for (sources, 0..) |_, n| stack[n] = try ops.reshape(srcs[n], &.{ 1, t, h });
    const all = try ops.concat(stack[0..sources.len], 0);
    const q3 = try ops.reshape(query, &.{ 1, 1, h });
    const dots = try ops.reduce(try ops.binary(.mul, all, q3), 2, false, true);
    const sq = try ops.reduce(try ops.binary(.mul, all, all), 2, false, true);
    const eps = try ops.scalar(1e-6, .float32);
    const stat = try un1(ops, mlx.mlx_rsqrt, try ops.binary(.add, try ops.binary(.div, sq, try ops.scalar(@floatFromInt(h), .float32)), eps));
    const qscale = try ops.scalar(1.0 / @sqrt(@as(f32, @floatFromInt(h))), .float32);
    const logits = try ops.binary(.mul, try ops.binary(.mul, dots, qscale), stat);
    const weights = try ops.softmax(logits, 0);
    var mixed = try ops.binary(.mul, weights, all);
    if (normalize_values) mixed = try ops.binary(.mul, mixed, stat);
    return ops.reduce(mixed, 0, false, false);
}

test "inkling2_ops: depthAttend matches ref_ops, with and without addend and normalize_values" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const a = testing.allocator;
    var ops = Ops{ .s = s };
    defer ops.deinit();
    const t: usize = 4;
    const h: usize = 5;
    const src_a = try gpuRand(a, t * h, 41);
    defer a.free(src_a);
    const src_b = try gpuRand(a, t * h, 42);
    defer a.free(src_b);
    const add = try gpuRand(a, t * h, 43);
    defer a.free(add);
    const query = try gpuRand(a, h, 44);
    defer a.free(query);
    const ah = try f32Data(src_a, &.{ @intCast(t), @intCast(h) });
    defer _ = mlx.mlx_array_free(ah);
    const bh = try f32Data(src_b, &.{ @intCast(t), @intCast(h) });
    defer _ = mlx.mlx_array_free(bh);
    const dh = try f32Data(add, &.{ @intCast(t), @intCast(h) });
    defer _ = mlx.mlx_array_free(dh);
    const qh = try f32Data(query, &.{@intCast(h)});
    defer _ = mlx.mlx_array_free(qh);
    const two = [_]Arr{ ah, bh };
    const with_add = [_]Arr{ ah, dh };
    for ([_]bool{ false, true }) |norm| {
        const r = try depthAttend(&ops, &two, null, qh, norm);
        try mlx.check(mlx.mlx_array_eval(r));
        const ref_out = try a.alloc(f32, t * h);
        defer a.free(ref_out);
        const srcs = [_][]const f32{ src_a, src_b };
        try ref_ops.depthAttend(&srcs, null, query, t, h, norm, ref_out);
        try expectClose(ref_out, (mlx.mlx_array_data_float32(r) orelse return error.HostRead)[0 .. t * h]);
        const r2 = try depthAttend(&ops, &with_add, dh, qh, norm);
        try mlx.check(mlx.mlx_array_eval(r2));
        const ref2 = try a.alloc(f32, t * h);
        defer a.free(ref2);
        const srcs2 = [_][]const f32{ src_a, add };
        try ref_ops.depthAttend(&srcs2, add, query, t, h, norm, ref2);
        try expectClose(ref2, (mlx.mlx_array_data_float32(r2) orelse return error.HostRead)[0 .. t * h]);
    }
}

test "inkling2_ops: depthAttend decode T=1 kernel matches the ops route and ref_ops, N=2,5,17" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const a = testing.allocator;
    var ops = Ops{ .s = s };
    defer ops.deinit();
    const h: usize = 7;
    const query = try gpuRand(a, h, 81);
    defer a.free(query);
    const qh = try f32Data(query, &.{@intCast(h)});
    defer _ = mlx.mlx_array_free(qh);
    for ([_]usize{ 2, 5, 17 }) |n| {
        var bufs: [17][]f32 = undefined;
        var arrs: [17]Arr = undefined;
        for (bufs[0..n], 0..) |*b, i| {
            b.* = try gpuRand(a, h, 100 + i);
            arrs[i] = try f32Data(b.*, &.{ 1, @intCast(h) });
        }
        defer {
            for (bufs[0..n]) |b| a.free(b);
        }
        defer {
            for (arrs[0..n]) |ar| _ = mlx.mlx_array_free(ar);
        }
        const add = try gpuRand(a, h, 200);
        defer a.free(add);
        const dh = try f32Data(add, &.{ 1, @intCast(h) });
        defer _ = mlx.mlx_array_free(dh);
        for ([_]bool{ false, true }) |norm| {
            for ([_]bool{ false, true }) |with_add| {
                // Las fuentes son siempre las originales: `depthAttend`/`depthAttendOps` suman el
                // addend en la última por su cuenta.
                const srcs: []const Arr = arrs[0..n];
                const addend: ?Arr = if (with_add) dh else null;
                const r = try depthAttend(&ops, srcs, addend, qh, norm);
                try mlx.check(mlx.mlx_array_eval(r));
                const got = (mlx.mlx_array_data_float32(r) orelse return error.HostRead)[0..h];
                // Ruta de ops (misma semántica, sin kernel).
                const r_ops = try depthAttendOps(&ops, srcs, addend, qh, norm);
                try mlx.check(mlx.mlx_array_eval(r_ops));
                try expectClose(got, (mlx.mlx_array_data_float32(r_ops) orelse return error.HostRead)[0..h]);
                // Oráculo CPU.
                const ref_out = try a.alloc(f32, h);
                defer a.free(ref_out);
                var src_slices: [17][]const f32 = undefined;
                for (bufs[0..n], 0..) |b, i| src_slices[i] = b;
                try ref_ops.depthAttend(src_slices[0..n], if (with_add) add else null, query, 1, h, norm, ref_out);
                try expectClose(ref_out, got);
            }
        }
    }
}

test "inkling2_ops: depthAttend block kernel T=2,5,8,16 matches the ops route and ref_ops, N=2,5,17" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const a = testing.allocator;
    const h: usize = 7;
    const query = try gpuRand(a, h, 301);
    defer a.free(query);
    const qh = try f32Data(query, &.{@intCast(h)});
    defer _ = mlx.mlx_array_free(qh);
    for ([_]usize{ 2, 5, 8, 16 }) |t| {
        for ([_]usize{ 2, 5, 17 }) |n| {
            // `Ops` es un scratch de slots que se libera en `deinit`: uno nuevo por (t, n) como el
            // resto de los tests de kernels, para no acumular grafos entre casos.
            var ops = Ops{ .s = s };
            defer ops.deinit();
            var bufs: [17][]f32 = undefined;
            var arrs: [17]Arr = undefined;
            for (bufs[0..n], 0..) |*b, i| {
                b.* = try gpuRand(a, t * h, 400 + t * 100 + i);
                arrs[i] = try f32Data(b.*, &.{ @intCast(t), @intCast(h) });
            }
            defer {
                for (bufs[0..n]) |b| a.free(b);
            }
            defer {
                for (arrs[0..n]) |ar| _ = mlx.mlx_array_free(ar);
            }
            const add = try gpuRand(a, t * h, 500 + t);
            defer a.free(add);
            const dh = try f32Data(add, &.{ @intCast(t), @intCast(h) });
            defer _ = mlx.mlx_array_free(dh);
            for ([_]bool{ false, true }) |norm| {
                for ([_]bool{ false, true }) |with_add| {
                    // Las fuentes son siempre las originales: `depthAttend`/`depthAttendOps` suman el
                    // addend en la última por su cuenta.
                    const srcs: []const Arr = arrs[0..n];
                    const addend: ?Arr = if (with_add) dh else null;
                    const r = try depthAttend(&ops, srcs, addend, qh, norm);
                    try mlx.check(mlx.mlx_array_eval(r));
                    const got = (mlx.mlx_array_data_float32(r) orelse return error.HostRead)[0 .. t * h];
                    // Ruta de ops (misma semántica, sin kernel).
                    const r_ops = try depthAttendOps(&ops, srcs, addend, qh, norm);
                    try mlx.check(mlx.mlx_array_eval(r_ops));
                    try expectClose(got, (mlx.mlx_array_data_float32(r_ops) orelse return error.HostRead)[0 .. t * h]);
                    // Oráculo CPU.
                    const ref_out = try a.alloc(f32, t * h);
                    defer a.free(ref_out);
                    var src_slices: [17][]const f32 = undefined;
                    for (bufs[0..n], 0..) |b, i| src_slices[i] = b;
                    try ref_ops.depthAttend(src_slices[0..n], if (with_add) add else null, query, t, h, norm, ref_out);
                    try expectClose(ref_out, got);
                }
            }
        }
    }
}


/// `ref_ops.softcapSwiGLU`, elementwise:
/// `out = (gate_cap*tanh(gate/gate_cap)*sigmoid(gate)) * (up_cap*tanh(up/up_cap))`.
pub fn softcapSwiGLU(ops: *Ops, gate: Arr, up: Arr, gate_cap: f32, up_cap: f32) !Arr {
    const gs = mlx.getShape(gate);
    const us = mlx.getShape(up);
    if (gs.len != us.len) return error.ShapeMismatch;
    for (gs, us) |g, u| if (g != u) return error.ShapeMismatch;
    const gci = try ops.scalar(1.0 / gate_cap, .float32);
    const uci = try ops.scalar(1.0 / up_cap, .float32);
    const gc = try ops.scalar(gate_cap, .float32);
    const uc = try ops.scalar(up_cap, .float32);
    const gcap = try ops.binary(.mul, gc, try un1(ops, mlx.mlx_tanh, try ops.binary(.mul, gate, gci)));
    const gsig = try ops.unary(.sigmoid, gate);
    const ucap = try ops.binary(.mul, uc, try un1(ops, mlx.mlx_tanh, try ops.binary(.mul, up, uci)));
    return ops.binary(.mul, try ops.binary(.mul, gcap, gsig), ucap);
}

test "inkling2_ops: softcapSwiGLU matches ref_ops" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const a = testing.allocator;
    var ops = Ops{ .s = s };
    defer ops.deinit();
    const n: usize = 12;
    const gate = try gpuRand(a, n, 51);
    defer a.free(gate);
    const up = try gpuRand(a, n, 52);
    defer a.free(up);
    const gh = try f32Data(gate, &.{@intCast(n)});
    defer _ = mlx.mlx_array_free(gh);
    const uh = try f32Data(up, &.{@intCast(n)});
    defer _ = mlx.mlx_array_free(uh);
    const r = try softcapSwiGLU(&ops, gh, uh, 2.0, 3.0);
    try mlx.check(mlx.mlx_array_eval(r));
    const ref_out = try a.alloc(f32, n);
    defer a.free(ref_out);
    try ref_ops.softcapSwiGLU(gate, up, 2.0, 3.0, ref_out);
    try expectClose(ref_out, (mlx.mlx_array_data_float32(r) orelse return error.HostRead)[0..n]);
}

/// Salidas de `route`: `picks [T, k]` u32 y `weights [T, k]` f32, propiedad de `ops`.
const Routed = struct { picks: Arr, weights: Arr };

/// Kernel Metal fusionado de bloques cortos (`1 <= T <= 16`): todo lo que sigue al matmul en un
/// solo dispatch — `scores = sigmoid(logits)`, `key = scores + bias`, los `top_k` de mayor `key`
/// (desempate: índice menor primero, igual que el argsort de MLX), `w = scores[picks] / (sum + 1e-20) * scale`.
/// Salidas `picks [T, k]` u32 y `weights [T, k]` f32; `logits` y `bias` ya contiguos `.float32`,
/// con `E`, `K`, `TG` y `scale` (en bits) como template args. Un threadgroup por fila: cada hilo
/// saca el score de sus expertos, los rankea contando cuántos le ganan (mayor key, o igual con
/// índice menor) y escribe sus picks y pesos.
const ROUTE_DECODE_SOURCE: [:0]const u8 =
    \\const int tid = thread_position_in_threadgroup.x;
    \\const int row = threadgroup_position_in_grid.x;
    \\const float scale = as_type<float>(SCALE_BITS);
    \\threadgroup float sc[E];
    \\threadgroup float ky[E];
    \\threadgroup uint pk[K];
    \\const size_t base = size_t(row) * E;
    \\for (int j = tid; j < E; j += TG) {
    \\  const float s = 1.0f / (1.0f + exp(-logits[base + j]));
    \\  sc[j] = s;
    \\  ky[j] = s + bias[j];
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\for (int j = tid; j < E; j += TG) {
    \\  int rank = 0;
    \\  for (int f = 0; f < E; ++f) {
    \\    if (f != j && (ky[f] > ky[j] || (ky[f] == ky[j] && f < j))) ++rank;
    \\  }
    \\  if (rank < K) pk[rank] = uint(j);
    \\}
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\float sum = 0.0f;
    \\for (int i = 0; i < K; ++i) sum += sc[pk[i]];
    \\sum += 1e-20f;
    \\for (int i = tid; i < K; i += TG) {
    \\  picks[size_t(row) * K + i] = pk[i];
    \\  weights[size_t(row) * K + i] = sc[pk[i]] / sum * scale;
    \\}
;

var route_decode_def = metal_def.Def{
    .name = "inkling2_route_decode",
    .ins = &.{ "logits", "bias" },
    .outs = &.{ "picks", "weights" },
    .source = ROUTE_DECODE_SOURCE,
};

/// `route` por el kernel fusionado (`1 <= T <= 16`, ya validadas las formas): el matmul
/// `logits = x @ router^T` queda como está y todo lo demás sale de un solo dispatch.
fn routeKernel(ops: *Ops, x: Arr, router: Arr, bias: Arr, top_k: c_int, scale: f32) !Routed {
    const xs = mlx.getShape(x);
    const rs = mlx.getShape(router);
    const t: c_int = xs[0];
    const e: c_int = rs[0];
    const logits = try ops.binary(.mm, x, try ops.transpose(router, &[_]c_int{ 1, 0 }));
    const l32 = try ops.contiguous(try ops.cast(logits, .float32));
    const b32 = try ops.contiguous(try ops.cast(bias, .float32));
    const tg: usize = @min((@as(usize, @intCast(e)) + 31) / 32 * 32, 1024);
    const shape_out = [_]c_int{ t, top_k };
    const ints = [_]metal_def.Tmpl{
        .{ .name = "E", .v = e },
        .{ .name = "K", .v = top_k },
        .{ .name = "TG", .v = @intCast(tg) },
        .{ .name = "SCALE_BITS", .v = @as(c_int, @bitCast(scale)) },
    };
    var result: [2]Arr = undefined;
    try metal_def.launch(
        ops.s,
        &route_decode_def,
        &.{ l32, b32 },
        &.{
            .{ .shape = &shape_out, .dt = .uint32 },
            .{ .shape = &shape_out, .dt = .float32 },
        },
        // El `grid` de MLX es en HILOS (dispatch_threads), no en threadgroups: T grupos de TG.
        .{ @as(usize, @intCast(t)) * tg, 1, 1 },
        .{ tg, 1, 1 },
        &ints,
        &.{},
        &result,
    );
    return .{ .picks = try ops.own(result[0]), .weights = try ops.own(result[1]) };
}

/// `ref_ops.route` for a sequence: `scores = sigmoid(x @ router^T)` (`x` `[T, H]`, `router`
/// `[E, H]`), the top-`k` experts picked by `scores + bias` (ties: lower index first, output
/// sorted by descending key), and the weights from the unbiased scores over their sum plus
/// 1e-20, times `scale`. Bloques cortos (`1 <= T <= 16`, `E <= 2048`) van por el kernel Metal
/// fusionado (`routeKernel`); con más filas, la ruta de ops (`routeOps`). An arch never reaches
/// into another arch's folder.
/// The returned `picks` `[T, k]` u32 and `weights` `[T, k]` f32 are owned by `ops`.
pub fn route(ops: *Ops, x: Arr, router: Arr, bias: Arr, top_k: c_int, scale: f32) !Routed {
    const xs = mlx.getShape(x);
    const rs = mlx.getShape(router);
    const bs = mlx.getShape(bias);
    if (xs.len != 2 or rs.len != 2 or bs.len != 1) return error.ShapeMismatch;
    if (xs[1] != rs[1] or rs[0] != bs[0] or top_k < 1 or top_k > rs[0]) return error.ShapeMismatch;
    // El kernel guarda `sc`/`ky` de E floats en threadgroup memory: E <= 2048 cabe con margen.
    if (xs[0] >= 1 and xs[0] <= 16 and rs[0] <= 2048) return routeKernel(ops, x, router, bias, top_k, scale);
    return routeOps(ops, x, router, bias, top_k, scale);
}

/// La ruta de ops MLX de `route` (cualquier T), ya validadas las formas.
fn routeOps(ops: *Ops, x: Arr, router: Arr, bias: Arr, top_k: c_int, scale: f32) !Routed {
    const logits = try ops.binary(.mm, x, try ops.transpose(router, &[_]c_int{ 1, 0 }));
    const scores = try ops.unary(.sigmoid, logits);
    // Descending key: argsort the negated key (MLX's sort keeps equal keys in index order).
    const neg_key = try ops.binary(.mul, try ops.binary(.add, scores, bias), try ops.scalar(-1.0, .float32));
    const order = try ops.slot();
    try mlx.check(mlx.mlx_argsort_axis(order, neg_key, 1, ops.s));
    const top = try ops.slice(order.*, 1, 0, top_k);
    const picked_scores = try takeAlong(ops, scores, top, 1);
    const sum = try ops.binary(.add, try ops.reduce(picked_scores, 1, false, true), try ops.scalar(1e-20, .float32));
    const weights = try ops.binary(.mul, try ops.binary(.div, picked_scores, sum), try ops.scalar(scale, .float32));
    return .{ .picks = try ops.contiguous(try ops.cast(top, .uint32)), .weights = try ops.contiguous(weights) };
}

test "inkling2_ops: route matches ref_ops per row" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const a = testing.allocator;
    var ops = Ops{ .s = s };
    defer ops.deinit();
    const t: usize = 4;
    const hidden: usize = 6;
    const experts: usize = 8;
    const top_k: c_int = 3;
    const scale: f32 = 2.5;
    const x = try gpuRand(a, t * hidden, 61);
    defer a.free(x);
    const router = try gpuRand(a, experts * hidden, 62);
    defer a.free(router);
    const bias = try gpuRand(a, experts, 63);
    defer a.free(bias);
    const xh = try f32Data(x, &.{ @intCast(t), @intCast(hidden) });
    defer _ = mlx.mlx_array_free(xh);
    const rh = try f32Data(router, &.{ @intCast(experts), @intCast(hidden) });
    defer _ = mlx.mlx_array_free(rh);
    const bh = try f32Data(bias, &.{@intCast(experts)});
    defer _ = mlx.mlx_array_free(bh);
    const r = try route(&ops, xh, rh, bh, top_k, scale);
    try mlx.check(mlx.mlx_array_eval(r.picks));
    try mlx.check(mlx.mlx_array_eval(r.weights));
    const got_idx = (mlx.mlx_array_data_uint32(r.picks) orelse return error.HostRead)[0 .. t * @as(usize, @intCast(top_k))];
    const got_w = (mlx.mlx_array_data_float32(r.weights) orelse return error.HostRead)[0 .. t * @as(usize, @intCast(top_k))];
    const ref_idx = try a.alloc(u32, t * @as(usize, @intCast(top_k)));
    defer a.free(ref_idx);
    const ref_w = try a.alloc(f32, t * @as(usize, @intCast(top_k)));
    defer a.free(ref_w);
    for (0..t) |row| {
        try ref_ops.route(x[row * hidden ..][0..hidden], router, bias, @intCast(top_k), scale, ref_idx[row * top_k ..][0..@intCast(top_k)], ref_w[row * top_k ..][0..@intCast(top_k)]);
    }
    try testing.expectEqualSlices(u32, ref_idx, got_idx);
    try expectClose(ref_w, got_w);
}

test "inkling2_ops: route decode kernel matches the ops route, T=1,5,16, 128 experts k=8, ties by lower index" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const a = testing.allocator;
    var ops = Ops{ .s = s };
    defer ops.deinit();
    const hidden: usize = 2304;
    const experts: usize = 128;
    const top_k: c_int = 8;
    const kt: usize = @intCast(top_k);
    const scale: f32 = 2.5;
    const router = try gpuRand(a, experts * hidden, 72);
    defer a.free(router);
    const bias = try gpuRand(a, experts, 73);
    defer a.free(bias);
    // Empate forzado: los expertos 10 y 77 comparten fila de router y sesgo, así sus `key` son
    // idénticos y el orden debe quedar por índice menor (10 antes que 77), como el argsort de MLX.
    @memcpy(router[77 * hidden ..][0..hidden], router[10 * hidden ..][0..hidden]);
    bias[10] = 5.0;
    bias[77] = 5.0;
    const rh = try f32Data(router, &.{ @intCast(experts), @intCast(hidden) });
    defer _ = mlx.mlx_array_free(rh);
    const bh = try f32Data(bias, &.{@intCast(experts)});
    defer _ = mlx.mlx_array_free(bh);
    for ([_]usize{ 1, 5, 16 }) |t| {
        const x = try gpuRand(a, t * hidden, 71 + t);
        defer a.free(x);
        const xh = try f32Data(x, &.{ @intCast(t), @intCast(hidden) });
        defer _ = mlx.mlx_array_free(xh);
        const kern = try route(&ops, xh, rh, bh, top_k, scale);
        const orut = try routeOps(&ops, xh, rh, bh, top_k, scale);
        try mlx.check(mlx.mlx_array_eval(kern.picks));
        try mlx.check(mlx.mlx_array_eval(kern.weights));
        try mlx.check(mlx.mlx_array_eval(orut.picks));
        try mlx.check(mlx.mlx_array_eval(orut.weights));
        const n = t * kt;
        const k_idx = (mlx.mlx_array_data_uint32(kern.picks) orelse return error.HostRead)[0..n];
        const o_idx = (mlx.mlx_array_data_uint32(orut.picks) orelse return error.HostRead)[0..n];
        const k_w = (mlx.mlx_array_data_float32(kern.weights) orelse return error.HostRead)[0..n];
        const o_w = (mlx.mlx_array_data_float32(orut.weights) orelse return error.HostRead)[0..n];
        try testing.expectEqualSlices(u32, o_idx, k_idx);
        for (k_w, o_w) |w, g| try testing.expectApproxEqAbs(w, g, 1e-6);
        for (0..t) |row| {
            var pos10: usize = kt;
            var pos77: usize = kt;
            for (0..kt) |j| {
                if (k_idx[row * kt + j] == 10) pos10 = j;
                if (k_idx[row * kt + j] == 77) pos77 = j;
            }
            try testing.expect(pos10 < kt and pos77 < kt);
            try testing.expect(pos10 < pos77);
        }
    }
}

const ref_attn = @import("inkling2_ref_attn.zig");

/// Take `indices` out of `a` along `axis` (MLX `take_along_axis`), result owned by `ops`.
fn takeAlong(ops: *Ops, a: Arr, indices: Arr, axis: c_int) !Arr {
    const out = try ops.slot();
    try mlx.check(mlx.mlx_take_along_axis(out, a, indices, axis, ops.s));
    return out.*;
}

/// Expand `[n, kvh, hd]` to contiguous GQA `[n, kvh*group, hd]`: q head `h` reads kv head `h/group`.
fn gqaExpand(ops: *Ops, x: Arr, n: c_int, kvh: c_int, group: c_int, hd: c_int) !Arr {
    const x4 = try ops.reshape(x, &.{ n, kvh, 1, hd });
    const b = try ops.broadcast(x4, &.{ n, kvh, group, hd });
    return ops.reshape(b, &.{ n, kvh * group, hd });
}

/// f32 solo si hace falta: la ruta de ops (no kernel) exige dtype f32 en los matmul, y la
/// historia K/V puede llegar en bf16; el kernel de decode ya lee bf16 directo.
fn f32IfNot(ops: *Ops, x: Arr) !Arr {
    if (mlx.mlx_array_dtype(x) == .float32) return x;
    return ops.cast(x, .float32);
}

/// The per-head learnable clip scales of `attention`: `q` `[heads*hd]`, `k` `[kvh*hd]`, `r`
/// `[heads*d_rel]`, each null = no scale.
pub const Scales = struct { q: ?Arr = null, k: ?Arr = null, r: ?Arr = null };

/// Kernel Metal fusionado de bloques cortos (`1 <= nq <= 16`): un threadgroup por (fila, cabeza q)
/// (`grid = nq*heads*TG`) recorre el KV por bloques de `BLK` posiciones con softmax en línea
/// (máximo y suma corridos, reescalando el acumulador de v), sin guardar todos los scores, e
/// integra la columna sink, la máscara causal + ventana y el gate sigmoide en un solo dispatch.
/// `qc [nq*heads,hd]`, `kc/vc [nh,kvh,hd]`, `bias [nq*heads,nh]` (sesgo relativo ya gathereado y
/// cero fuera de extent), `allowed [nq,nh]` (causal+ventana por fila, 1/0), `sinks [nq*heads]`,
/// `gate [nq*heads,hd]`; salida `out [nq,heads*hd]`. La causalidad ENTRE las filas del bloque la
/// porta la propia máscara `allowed` de cada fila (la fila `r`, posición `pos+r`, ve el KV hasta
/// su posición).
/// Los clips, tau, `rc @ proj` y el gather del sesgo quedan en ops MLX. `nh`/`kvh` se leen del
/// shape de `kc` (runtime), así una sola compilación sirve para cualquier longitud de contexto.
/// `kc`/`vc` pueden venir en f32 o bf16 (la historia K/V vive en bf16): MLX declara los punteros
/// con el dtype de cada array y el kernel convierte a `float` al leer, acumulando en f32. El
/// softmax arranca con `m = sinks[fila]`, `l = 1` (la columna sink sobre una fila de ceros) y cada
/// bloque entra con `l = l*exp(m-m_new) + suma`, `acc *= exp(m-m_new)`.
const ATTENTION_DECODE_SOURCE: [:0]const u8 =
    \\const int tgidx = threadgroup_position_in_grid.x;
    \\const int lane = thread_position_in_threadgroup.x;
    \\const int nh = kc_shape[0];
    \\const int kvh = kc_shape[1];
    \\const int heads = kvh * GROUP;
    \\const int row = tgidx / heads;
    \\const int h = tgidx % heads;
    \\const size_t qrow = size_t(row) * heads + h;
    \\const int g = h / GROUP;
    \\const float scale = rsqrt(float(HD));
    \\threadgroup float sc[BLK];
    \\threadgroup float acc[HD];
    \\threadgroup float red[TG];
    \\float m = sinks[qrow];
    \\float l = 1.0f;
    \\for (int d = lane; d < HD; d += TG) acc[d] = 0.0f;
    \\for (int b = 0; b < nh; b += BLK) {
    \\  const int bhi = min(b + BLK, nh);
    \\  float lm = -1e30f;
    \\  for (int j = b + lane; j < bhi; j += TG) {
    \\    float dot = 0.0f;
    \\    #pragma clang loop unroll(full)
    \\    for (int d = 0; d < HD; ++d) dot += qc[qrow * HD + d] * float(kc[(size_t(j) * kvh + g) * HD + d]);
    \\    float s = dot * scale + bias[qrow * nh + j];
    \\    s = (allowed[size_t(row) * nh + j] > 0.5f) ? s : (s - 1e30f);
    \\    sc[j - b] = s;
    \\    lm = max(lm, s);
    \\  }
    \\  red[lane] = lm;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  #pragma clang loop unroll(full)
    \\  for (int s2 = TG / 2; s2 > 0; s2 >>= 1) {
    \\    if (lane < s2) red[lane] = max(red[lane], red[lane + s2]);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\  const float bm = red[0];
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  const float nm = max(m, bm);
    \\  const float rsc = exp(m - nm);
    \\  float ls = 0.0f;
    \\  for (int j = b + lane; j < bhi; j += TG) {
    \\    const float e = exp(sc[j - b] - nm);
    \\    sc[j - b] = e;
    \\    ls += e;
    \\  }
    \\  m = nm;
    \\  red[lane] = ls;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  #pragma clang loop unroll(full)
    \\  for (int s2 = TG / 2; s2 > 0; s2 >>= 1) {
    \\    if (lane < s2) red[lane] += red[lane + s2];
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\  l = l * rsc + red[0];
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  #pragma clang loop unroll(full)
    \\  for (int d = lane; d < HD; d += TG) {
    \\    acc[d] *= rsc;
    \\    float part = 0.0f;
    \\    for (int j = b; j < bhi; ++j) part += sc[j - b] * float(vc[(size_t(j) * kvh + g) * HD + d]);
    \\    acc[d] += part;
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\}
    \\for (int d = lane; d < HD; d += TG) {
    \\  const float gz = gate[qrow * HD + d];
    \\  out[qrow * HD + d] = acc[d] / l * (1.0f / (1.0f + exp(-gz)));
    \\}
;

var attention_decode_def = metal_def.Def{
    .name = "inkling2_attention_decode",
    .ins = &.{ "qc", "kc", "vc", "bias", "allowed", "sinks", "gate" },
    .outs = &.{ "out" },
    .source = ATTENTION_DECODE_SOURCE,
};

/// Lanza `attention_decode_def`. `qc [nq*heads,hd]`, `kc/vc [nh,kvh,hd]`, `bias [nq*heads,nh]`,
/// `allowed [nq,nh]`, `sinks [nq*heads]`, `gate [nq*heads,hd]`; devuelve `out [nq,heads*hd]`.
fn attentionDecode(
    ops: *Ops,
    qc: Arr,
    kc: Arr,
    vc: Arr,
    bias: Arr,
    allowed: Arr,
    sinks: Arr,
    gate: Arr,
    nq: c_int,
    heads: c_int,
    group: c_int,
    hd: c_int,
) !Arr {
    const tg: usize = 128;
    const qc32 = try ops.contiguous(try ops.cast(try ops.reshape(qc, &.{ nq * heads * hd }), .float32));
    // K/V sin copia a f32: el kernel lee bf16/f32 según el dtype del array y acumula en f32.
    const nh: c_int = @intCast(mlx.getShape(kc)[0]);
    const bias32 = try ops.contiguous(try ops.cast(try ops.reshape(bias, &.{ nq * heads * nh }), .float32));
    const allowed32 = try ops.contiguous(try ops.cast(try ops.reshape(allowed, &.{ nq, nh }), .float32));
    const sinks32 = try ops.contiguous(try ops.cast(try ops.reshape(sinks, &.{ nq * heads }), .float32));
    const gate32 = try ops.contiguous(try ops.cast(try ops.reshape(gate, &.{ nq * heads * hd }), .float32));
    const shape_out = [_]c_int{ nq, heads * hd };
    const ints = [_]metal_def.Tmpl{
        .{ .name = "HD", .v = hd },
        .{ .name = "GROUP", .v = group },
        .{ .name = "TG", .v = @intCast(tg) },
        .{ .name = "BLK", .v = 1024 },
    };
    var result: [1]Arr = undefined;
    try metal_def.launch(
        ops.s,
        &attention_decode_def,
        &.{ qc32, kc, vc, bias32, allowed32, sinks32, gate32 },
        &.{.{ .shape = &shape_out, .dt = .float32 }},
        .{ @as(usize, @intCast(nq * heads)) * tg, 1, 1 },
        .{ tg, 1, 1 },
        &ints,
        &.{},
        &result,
    );
    return ops.own(result[0]);
}

/// Kernel Metal split-KV (flash-decoding) fase 1: un threadgroup por (fila, cabeza q, trozo de KV)
/// (`grid = nq*heads*S*tg`) recorre SU trozo `[lo, hi)` con softmax en línea (máximo y suma
/// corridos, reescalando el acumulador de v) y escribe el triple parcial `m, l, acc[HD]` en
/// `part[(qrow*S + s)*(HD+2) .. +HD+2]`. El softmax de cada trozo arranca en `m = -1e30, l = 0`
/// (la columna sink la integra la fase de combinación). Mismo `bias`/`allowed`/`sinks`/`gate` que
/// el kernel de bloques cortos (y el mismo `kc`/`vc` f32 o bf16, leyendo con conversión a
/// `float`); `S = min(ceil(nh/1024), 64)` y `chunk = ceil(nh/S)` se derivan en runtime del shape
/// de `kc`, así una sola compilación sirve para cualquier longitud de contexto.
const ATTENTION_SPLIT_SOURCE: [:0]const u8 =
    \\const int tgidx = threadgroup_position_in_grid.x;
    \\const int lane = thread_position_in_threadgroup.x;
    \\const int nh = kc_shape[0];
    \\const int kvh = kc_shape[1];
    \\const int heads = kvh * GROUP;
    \\const int S = min((nh + 1023) / 1024, 64);
    \\const int chunk = (nh + S - 1) / S;
    \\const int qrow = tgidx / S;
    \\const int s = tgidx % S;
    \\const int h = qrow % heads;
    \\const int row = qrow / heads;
    \\const int g = h / GROUP;
    \\const float scale = rsqrt(float(HD));
    \\const int lo = s * chunk;
    \\const int hi = min(lo + chunk, nh);
    \\threadgroup float sc[BLK];
    \\threadgroup float acc[HD];
    \\threadgroup float red[TG];
    \\float m = -1e30f;
    \\float l = 0.0f;
    \\for (int d = lane; d < HD; d += TG) acc[d] = 0.0f;
    \\for (int b = lo; b < hi; b += BLK) {
    \\  const int bhi = min(b + BLK, hi);
    \\  float lm = -1e30f;
    \\  for (int j = b + lane; j < bhi; j += TG) {
    \\    float dot = 0.0f;
    \\    #pragma clang loop unroll(full)
    \\    for (int d = 0; d < HD; ++d) dot += qc[qrow * HD + d] * kc[(size_t(j) * kvh + g) * HD + d];
    \\    float sv = dot * scale + bias[qrow * nh + j];
    \\    sv = (allowed[size_t(row) * nh + j] > 0.5f) ? sv : (sv - 1e30f);
    \\    sc[j - b] = sv;
    \\    lm = max(lm, sv);
    \\  }
    \\  red[lane] = lm;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  #pragma clang loop unroll(full)
    \\  for (int s2 = TG / 2; s2 > 0; s2 >>= 1) {
    \\    if (lane < s2) red[lane] = max(red[lane], red[lane + s2]);
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\  const float bm = red[0];
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  const float nm = max(m, bm);
    \\  const float rsc = exp(m - nm);
    \\  float ls = 0.0f;
    \\  for (int j = b + lane; j < bhi; j += TG) {
    \\    const float e = exp(sc[j - b] - nm);
    \\    sc[j - b] = e;
    \\    ls += e;
    \\  }
    \\  m = nm;
    \\  red[lane] = ls;
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  #pragma clang loop unroll(full)
    \\  for (int s2 = TG / 2; s2 > 0; s2 >>= 1) {
    \\    if (lane < s2) red[lane] += red[lane + s2];
    \\    threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  }
    \\  l = l * rsc + red[0];
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\  #pragma clang loop unroll(full)
    \\  for (int d = lane; d < HD; d += TG) {
    \\    acc[d] *= rsc;
    \\    float part = 0.0f;
    \\    for (int j = b; j < bhi; ++j) part += sc[j - b] * float(vc[(size_t(j) * kvh + g) * HD + d]);
    \\    acc[d] += part;
    \\  }
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\}
    \\const size_t base = (size_t(qrow) * S + s) * (HD + 2);
    \\part[base] = m;
    \\part[base + 1] = l;
    \\for (int d = lane; d < HD; d += TG) part[base + 2 + d] = acc[d];
;

var attention_split_def = metal_def.Def{
    .name = "inkling2_attention_split",
    .ins = &.{ "qc", "kc", "vc", "bias", "allowed" },
    .outs = &.{ "part" },
    .source = ATTENTION_SPLIT_SOURCE,
};

/// Kernel Metal split-KV fase 2 (combinación): un threadgroup por (fila, cabeza q) lee los `S`
/// parciales de `part`, toma `M = max(sink, m_s)`, integra la columna sink (`m = sink`, `l = 1`,
/// `acc = 0`, como arranca el softmax del kernel de bloques cortos), `L = exp(sink−M) + Σ
/// l_s·exp(m_s−M)`, y escribe `out = (Σ acc_s·exp(m_s−M)) / L * sigmoid(gate)`.
const ATTENTION_COMBINE_SOURCE: [:0]const u8 =
    \\const int tgidx = threadgroup_position_in_grid.x;
    \\const int lane = thread_position_in_threadgroup.x;
    \\const int nh = kc_shape[0];
    \\const int S = min((nh + 1023) / 1024, 64);
    \\const size_t qrow = size_t(tgidx);
    \\threadgroup float ws[64];
    \\threadgroup float red[TG];
    \\const float sink = sinks[qrow];
    \\float M = sink;
    \\for (int s = 0; s < S; ++s) M = max(M, part[(qrow * S + s) * (HD + 2)]);
    \\float lsum = 0.0f;
    \\for (int s = lane; s < S; s += TG) {
    \\  const size_t base = (qrow * S + s) * (HD + 2);
    \\  const float w = exp(part[base] - M);
    \\  ws[s] = w;
    \\  lsum += part[base + 1] * w;
    \\}
    \\red[lane] = lsum;
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\#pragma clang loop unroll(full)
    \\for (int s2 = TG / 2; s2 > 0; s2 >>= 1) {
    \\  if (lane < s2) red[lane] += red[lane + s2];
    \\  threadgroup_barrier(mem_flags::mem_threadgroup);
    \\}
    \\const float L = red[0] + exp(sink - M);
    \\threadgroup_barrier(mem_flags::mem_threadgroup);
    \\for (int d = lane; d < HD; d += TG) {
    \\  float a = 0.0f;
    \\  for (int s = 0; s < S; ++s) a += part[(qrow * S + s) * (HD + 2) + 2 + d] * ws[s];
    \\  const float gz = gate[qrow * HD + d];
    \\  out[qrow * HD + d] = a / L * (1.0f / (1.0f + exp(-gz)));
    \\}
;

var attention_combine_def = metal_def.Def{
    .name = "inkling2_attention_combine",
    .ins = &.{ "part", "sinks", "gate", "kc" },
    .outs = &.{ "out" },
    .source = ATTENTION_COMBINE_SOURCE,
};

/// Lanza la ruta split-KV de `attention_decode_def` para KV largo: fase 1 un threadgroup por
/// (fila, cabeza, trozo) con los parciales `m, l, acc` en `part [nq*heads*S, HD+2]`; fase 2 un
/// threadgroup por (fila, cabeza) combina los `S` parciales con la columna sink y el gate. Las
/// entradas y la salida son las mismas que `attentionDecode`.
fn attentionSplitDecode(
    ops: *Ops,
    qc: Arr,
    kc: Arr,
    vc: Arr,
    bias: Arr,
    allowed: Arr,
    sinks: Arr,
    gate: Arr,
    nq: c_int,
    heads: c_int,
    group: c_int,
    hd: c_int,
) !Arr {
    const tg: usize = 128;
    const qc32 = try ops.contiguous(try ops.cast(try ops.reshape(qc, &.{ nq * heads * hd }), .float32));
    // K/V sin copia a f32 (ver `attentionDecode`): el kernel lee bf16/f32 y acumula en f32.
    const nh: c_int = @intCast(mlx.getShape(kc)[0]);
    const bias32 = try ops.contiguous(try ops.cast(try ops.reshape(bias, &.{ nq * heads * nh }), .float32));
    const allowed32 = try ops.contiguous(try ops.cast(try ops.reshape(allowed, &.{ nq, nh }), .float32));
    const sinks32 = try ops.contiguous(try ops.cast(try ops.reshape(sinks, &.{ nq * heads }), .float32));
    const gate32 = try ops.contiguous(try ops.cast(try ops.reshape(gate, &.{ nq * heads * hd }), .float32));
    const S: c_int = @min(@divFloor(nh + 1023, 1024), 64);
    const ints = [_]metal_def.Tmpl{
        .{ .name = "HD", .v = hd },
        .{ .name = "GROUP", .v = group },
        .{ .name = "TG", .v = @intCast(tg) },
        .{ .name = "BLK", .v = 1024 },
    };
    const shape_part = [_]c_int{ @intCast(@as(usize, @intCast(nq * heads)) * @as(usize, @intCast(S)) * (@as(usize, @intCast(hd)) + 2)) };
    var part_res: [1]Arr = undefined;
    try metal_def.launch(
        ops.s,
        &attention_split_def,
        &.{ qc32, kc, vc, bias32, allowed32 },
        &.{.{ .shape = &shape_part, .dt = .float32 }},
        .{ @as(usize, @intCast(nq * heads * S)) * tg, 1, 1 },
        .{ tg, 1, 1 },
        &ints,
        &.{},
        &part_res,
    );
    const part = try ops.own(part_res[0]);
    const shape_out = [_]c_int{ nq, heads * hd };
    var result: [1]Arr = undefined;
    try metal_def.launch(
        ops.s,
        &attention_combine_def,
        &.{ part, sinks32, gate32, kc },
        &.{.{ .shape = &shape_out, .dt = .float32 }},
        .{ @as(usize, @intCast(nq * heads)) * tg, 1, 1 },
        .{ tg, 1, 1 },
        &ints,
        &.{},
        &result,
    );
    return ops.own(result[0]);
}

/// `ref_attn.attendRows` as one ops chain: tau (global layers with a floor), the l2 clips of q/k/r
/// (tau after the clip, q and r only), the gamma-less v RMSNorm, the rel-bias einsum `rc @ proj`
/// gathered per (q, kv) distance and zeroed outside `[0, extent)`, the causal + window mask, the
/// sink as an extra softmax column over a zero value row, and the sigmoid gate. Contiguous GQA:
/// q head `h` reads kv head `h / (heads/kv_heads)`. `q` `[nq, heads*hd]`, `k`/`v` `[nh, kvh*hd]`,
/// `r` `[nq, heads*d_rel]`, `gate` `[nq, heads*hd]`, `sinks` `[nq, heads]`, `proj`
/// `[d_rel, extent]`, positions host `[]const u32`. Result `[nq, heads*hd]`.
pub fn attention(
    ops: *Ops,
    layer: ref_attn.Layer,
    q: Arr,
    k: Arr,
    v: Arr,
    r: Arr,
    gate: Arr,
    sinks: Arr,
    scales: Scales,
    proj: Arr,
    q_pos: []const u32,
    kv_pos: []const u32,
) !Arr {
    return attentionImpl(ops, layer, q, k, v, r, gate, sinks, scales, proj, q_pos, kv_pos, false, true, null);
}

/// Igual que `attention`, pero asume que `k` ya pasó por `l2Clip(..., scales.k, layer.qk_threshold,
/// null)` y `v` ya pasó por `rms(v, .{}, layer.v_norm_eps)` (cuando `layer.v_norm_eps != null`),
/// por lo que omite esos pasos sobre la historia completa.
pub fn attentionPrepped(
    ops: *Ops,
    layer: ref_attn.Layer,
    q: Arr,
    k: Arr,
    v: Arr,
    r: Arr,
    gate: Arr,
    sinks: Arr,
    scales: Scales,
    proj: Arr,
    q_pos: []const u32,
    kv_pos: []const u32,
) !Arr {
    return attentionImpl(ops, layer, q, k, v, r, gate, sinks, scales, proj, q_pos, kv_pos, true, true, null);
}

/// `attentionPrepped` with the position-only arrays computed once (`posPrep`): in a decode step every visit of the
/// same layer kind shares them.
pub fn attentionPreppedPos(
    ops: *Ops,
    layer: ref_attn.Layer,
    q: Arr,
    k: Arr,
    v: Arr,
    r: Arr,
    gate: Arr,
    sinks: Arr,
    scales: Scales,
    proj: Arr,
    q_pos: []const u32,
    kv_pos: []const u32,
    pre: PosPrep,
) !Arr {
    return attentionImpl(ops, layer, q, k, v, r, gate, sinks, scales, proj, q_pos, kv_pos, true, true, pre);
}

/// What attention derives from positions alone (`layer`'s window, floor and extent): the gather index of the
/// relative bias, its validity, the causal + window mask, and tau.
pub const PosPrep = struct { idx3: Arr, valid3: Arr, allowed3: Arr, tau: ?Arr };

pub fn posPrep(ops: *Ops, layer: ref_attn.Layer, q_pos: []const u32, kv_pos: []const u32) !PosPrep {
    const heads: c_int = @intCast(layer.heads);
    const extent: c_int = @intCast(layer.extent);
    const nq: c_int = @intCast(q_pos.len);
    const nh: c_int = @intCast(kv_pos.len);
    // Positions as int64 columns; the distance matrix drives the gather, the bias validity and
    // the causal + window mask.
    const q32 = try mlx.newData(q_pos.ptr, &.{nq}, .uint32);
    defer _ = mlx.mlx_array_free(q32);
    const q_col = try ops.reshape(try ops.cast(q32, .int64), &.{ nq, 1 });
    const k32 = try mlx.newData(kv_pos.ptr, &.{nh}, .uint32);
    defer _ = mlx.mlx_array_free(k32);
    const k_row = try ops.reshape(try ops.cast(k32, .int64), &.{ 1, nh });
    const dist = try ops.binary(.sub, q_col, k_row);
    const zero64 = try ops.scalar(0, .int64);
    const ext_i = try ops.cast(try ops.scalar(@floatFromInt(extent), .float32), .int64);
    const idx = try ops.cast(try ops.binary(.min, try ops.binary(.max, dist, zero64), try ops.cast(try ops.scalar(@floatFromInt(extent - 1), .float32), .int64)), .int32);
    const idx3 = try ops.broadcast(try ops.reshape(idx, &.{ nq, 1, nh }), &.{ nq, heads, nh });
    // The mask is causal (+ window); the extent only zeroes the rel bias outside [0, extent).
    const ge0 = try un2(ops, mlx.mlx_greater_equal, dist, zero64);
    const lt_ext = try ops.binary(.less, dist, ext_i);
    var allowed = ge0;
    if (layer.window) |w| {
        const w_i = try ops.cast(try ops.scalar(@floatFromInt(w), .float32), .int64);
        allowed = try ops.binary(.land, ge0, try ops.binary(.less, dist, w_i));
    }
    const valid3 = try ops.reshape(try ops.cast(try ops.binary(.land, ge0, lt_ext), .float32), &.{ nq, 1, nh });
    const allowed3 = try ops.reshape(try ops.cast(allowed, .float32), &.{ nq, 1, nh });

    // tau: global layers with a floor only (ref_attn.logScalingTau, on the GPU).
    var tau: ?Arr = null;
    if (layer.window == null) if (layer.n_floor) |nf| {
        const eff = try ops.cast(try ops.binary(.add, q_col, try ops.scalar(1, .int64)), .float32);
        const ratio = try ops.binary(.max, try ops.binary(.div, eff, try ops.scalar(@floatFromInt(nf), .float32)), try ops.scalar(1.0, .float32));
        const lg = try un1(ops, mlx.mlx_log, ratio);
        tau = try ops.reshape(try ops.binary(.add, try ops.scalar(1.0, .float32), try ops.binary(.mul, lg, try ops.scalar(layer.alpha, .float32))), &.{nq});
    };
    return .{ .idx3 = idx3, .valid3 = valid3, .allowed3 = allowed3, .tau = tau };
}

fn attentionImpl(
    ops: *Ops,
    layer: ref_attn.Layer,
    q: Arr,
    k: Arr,
    v: Arr,
    r: Arr,
    gate: Arr,
    sinks: Arr,
    scales: Scales,
    proj: Arr,
    q_pos: []const u32,
    kv_pos: []const u32,
    kv_prepped: bool,
    use_kernel: bool,
    pre: ?PosPrep,
) !Arr {
    const hd: c_int = @intCast(layer.head_dim);
    const heads: c_int = @intCast(layer.heads);
    const kvh: c_int = @intCast(layer.kv_heads);
    const dr: c_int = @intCast(layer.d_rel);
    const extent: c_int = @intCast(layer.extent);
    if (hd == 0 or kvh == 0 or dr == 0 or extent == 0 or @rem(heads, kvh) != 0) return error.ShapeMismatch;
    const group: c_int = @divExact(heads, kvh);
    const qs = mlx.getShape(q);
    const ks = mlx.getShape(k);
    const vs = mlx.getShape(v);
    const rs = mlx.getShape(r);
    const gts = mlx.getShape(gate);
    const sns = mlx.getShape(sinks);
    const ps = mlx.getShape(proj);
    if (qs.len != 2 or qs[1] != heads * hd) return error.ShapeMismatch;
    if (ks.len != 2 or ks[1] != kvh * hd) return error.ShapeMismatch;
    if (vs.len != 2 or vs[0] != ks[0] or vs[1] != ks[1]) return error.ShapeMismatch;
    if (rs.len != 2 or rs[0] != qs[0] or rs[1] != heads * dr) return error.ShapeMismatch;
    if (gts.len != 2 or gts[0] != qs[0] or gts[1] != qs[1]) return error.ShapeMismatch;
    if (sns.len != 2 or sns[0] != qs[0] or sns[1] != heads) return error.ShapeMismatch;
    if (ps.len != 2 or ps[0] != dr or ps[1] != extent) return error.ShapeMismatch;
    const nq: c_int = qs[0];
    const nh: c_int = ks[0];
    if (q_pos.len != @as(usize, @intCast(nq)) or kv_pos.len != @as(usize, @intCast(nh))) return error.ShapeMismatch;

    const pp = pre orelse try posPrep(ops, layer, q_pos, kv_pos);
    const idx3 = pp.idx3;
    const valid3 = pp.valid3;
    const allowed3 = pp.allowed3;
    const tau = pp.tau;

    // The prologue: v gets the gamma-less RMSNorm; q, k, r get their l2 clips (tau after).
    var v3 = try ops.reshape(v, &.{ nh, kvh, hd });
    if (!kv_prepped) {
        if (layer.v_norm_eps) |eps| v3 = try ops.rms(v3, .{}, eps);
    }
    const qc = try l2Clip(ops, try ops.reshape(q, &.{ nq, heads, hd }), scales.q, layer.qk_threshold, tau);
    const kc: Arr = if (kv_prepped)
        try ops.reshape(k, &.{ nh, kvh, hd })
    else
        try l2Clip(ops, try ops.reshape(k, &.{ nh, kvh, hd }), scales.k, layer.qk_threshold, null);
    const rc = try l2Clip(ops, try ops.reshape(r, &.{ nq, heads, dr }), scales.r, layer.rel_threshold, tau);

    // The rel bias: rc @ proj, gathered per distance, zeroed outside [0, extent).
    const rel = try ops.reshape(try ops.binary(.mm, try ops.reshape(rc, &.{ nq * heads, dr }), proj), &.{ nq, heads, extent });
    const bias = try ops.binary(.mul, try takeAlong(ops, rel, idx3, 2), valid3);

    // Caso bloque corto (`1 <= nq <= 16`): un kernel por (fila, cabeza q) fusiona scores + máscara
    // + softmax con la columna sink + mezcla de v + gate sigmoide. Los clips, tau, `rc @ proj` y el
    // gather del sesgo quedan en ops MLX (arriba); el kernel recorre el KV por bloques con softmax
    // en línea, así que sirve para cualquier `nh`. La causalidad entre filas del bloque ya vive en
    // `allowed` (fila r, posición pos+r). Se toma sólo si `use_kernel`; el resto cae a ops.
    // Con KV largo (`nh > 2048`) y pocas filas × cabezas un threadgroup por (fila, cabeza) deja la
    // GPU ociosa, así que se parte el KV en `S` trozos (flash-decoding): fase 1 un threadgroup por
    // (fila, cabeza, trozo) y fase 2 combina los parciales con la columna sink y el gate. Medido en
    // la Studio: T=1 72→46 ms y T=2..8 también mejoran partiendo; con T=16 (24 cabezas = 384
    // threadgroups) el kernel completo ya llena la GPU y partir sólo añade overhead (148→164 ms),
    // por eso el camino partido exige además `nq*heads` bajo.
    if (use_kernel and nq >= 1 and nq <= 16) {
        if (nh > 2048 and nq * heads < 320) return attentionSplitDecode(ops, qc, kc, v3, bias, allowed3, sinks, gate, nq, heads, group, hd);
        return attentionDecode(ops, qc, kc, v3, bias, allowed3, sinks, gate, nq, heads, group, hd);
    }

    // The scores: q . k over head_dim, scaled, plus the bias; masked entries go to -1e30.
    const kce = try gqaExpand(ops, try f32IfNot(ops, kc), nh, kvh, group, hd);
    const qt = try ops.transpose(qc, &.{ 1, 0, 2 });
    const kt = try ops.transpose(kce, &.{ 1, 2, 0 });
    var scores = try ops.binary(.mm, qt, kt);
    scores = try ops.binary(.mul, scores, try ops.scalar(1.0 / @sqrt(@as(f32, @floatFromInt(hd))), .float32));
    scores = try ops.transpose(scores, &.{ 1, 0, 2 });
    scores = try ops.binary(.add, scores, bias);
    const one = try ops.scalar(1.0, .float32);
    const masked = try ops.binary(.add, scores, try ops.binary(.mul, try ops.binary(.sub, allowed3, one), try ops.scalar(1e30, .float32)));

    // The sink joins the softmax as one extra column over a zero value row.
    const ext_scores = try ops.concat(&.{ masked, try ops.reshape(sinks, &.{ nq, heads, 1 }) }, 2);
    const weights = try ops.softmax(ext_scores, 2);
    const ve = try gqaExpand(ops, try f32IfNot(ops, v3), nh, kvh, group, hd);
    const v_ext = try ops.concat(&.{ ve, try ops.zeros(&.{ 1, heads, hd }, .float32) }, 0);
    var out = try ops.binary(.mm, try ops.transpose(weights, &.{ 1, 0, 2 }), try ops.transpose(v_ext, &.{ 1, 0, 2 }));
    out = try ops.reshape(try ops.transpose(out, &.{ 1, 0, 2 }), &.{ nq, heads * hd });
    return ops.binary(.mul, out, try ops.unary(.sigmoid, gate));
}

fn attendCase(
    a: std.mem.Allocator,
    ops: *Ops,
    layer: ref_attn.Layer,
    t: usize,
    seed: u64,
    window_positions: bool,
) !void {
    const heads: usize = layer.heads;
    const kvh: usize = layer.kv_heads;
    const hd: usize = layer.head_dim;
    const dr: usize = layer.d_rel;
    const ext: usize = layer.extent;
    const q = try gpuRand(a, t * heads * hd, seed);
    defer a.free(q);
    const k = try gpuRand(a, t * kvh * hd, seed + 1);
    defer a.free(k);
    const v = try gpuRand(a, t * kvh * hd, seed + 2);
    defer a.free(v);
    const r = try gpuRand(a, t * heads * dr, seed + 3);
    defer a.free(r);
    const gate = try gpuRand(a, t * heads * hd, seed + 4);
    defer a.free(gate);
    const sinks = try gpuRand(a, t * heads, seed + 5);
    defer a.free(sinks);
    const proj = try gpuRand(a, dr * ext, seed + 6);
    defer a.free(proj);
    const qs = try gpuRand(a, heads * hd, seed + 7);
    defer a.free(qs);
    const ks = try gpuRand(a, kvh * hd, seed + 8);
    defer a.free(ks);
    const rs = try gpuRand(a, heads * dr, seed + 9);
    defer a.free(rs);
    const positions = try a.alloc(u32, t);
    defer a.free(positions);
    for (0..t) |i| positions[i] = if (window_positions) @intCast(i * 3) else @intCast(i);

    const qh = try f32Data(q, &.{ @intCast(t), @intCast(heads * hd) });
    defer _ = mlx.mlx_array_free(qh);
    const kh = try f32Data(k, &.{ @intCast(t), @intCast(kvh * hd) });
    defer _ = mlx.mlx_array_free(kh);
    const vh = try f32Data(v, &.{ @intCast(t), @intCast(kvh * hd) });
    defer _ = mlx.mlx_array_free(vh);
    const rh = try f32Data(r, &.{ @intCast(t), @intCast(heads * dr) });
    defer _ = mlx.mlx_array_free(rh);
    const gh = try f32Data(gate, &.{ @intCast(t), @intCast(heads * hd) });
    defer _ = mlx.mlx_array_free(gh);
    const sh = try f32Data(sinks, &.{ @intCast(t), @intCast(heads) });
    defer _ = mlx.mlx_array_free(sh);
    const ph = try f32Data(proj, &.{ @intCast(dr), @intCast(ext) });
    defer _ = mlx.mlx_array_free(ph);
    const qsh = try f32Data(qs, &.{@intCast(heads * hd)});
    defer _ = mlx.mlx_array_free(qsh);
    const ksh = try f32Data(ks, &.{@intCast(kvh * hd)});
    defer _ = mlx.mlx_array_free(ksh);
    const rsh = try f32Data(rs, &.{@intCast(heads * dr)});
    defer _ = mlx.mlx_array_free(rsh);

    const ref_out = try a.alloc(f32, t * heads * hd);
    defer a.free(ref_out);
    try ref_attn.attend(a, layer, q, k, v, r, gate, sinks, qs, ks, rs, proj, positions, ref_out);

    const got = try attention(ops, layer, qh, kh, vh, rh, gh, sh, .{ .q = qsh, .k = ksh, .r = rsh }, ph, positions, positions);
    try mlx.check(mlx.mlx_array_eval(got));
    try expectClose(ref_out, (mlx.mlx_array_data_float32(got) orelse return error.HostRead)[0 .. t * heads * hd]);
}

test "inkling2_ops: attention global layer with tau and distances past the extent matches ref_attn" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const a = testing.allocator;
    var ops = Ops{ .s = s };
    defer ops.deinit();
    // GQA 4 q heads over 2 kv heads, extent 3 < the largest distance 4, tau past the floor.
    const layer = ref_attn.Layer{
        .heads = 4,
        .kv_heads = 2,
        .head_dim = 3,
        .d_rel = 2,
        .extent = 3,
        .qk_threshold = 1.5,
        .rel_threshold = 1.5,
        .n_floor = 2,
        .alpha = 0.5,
        .v_norm_eps = 1e-6,
    };
    try attendCase(a, &ops, layer, 5, 71, false);
}

test "inkling2_ops: attention local layer with a sliding window matches ref_attn" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const a = testing.allocator;
    var ops = Ops{ .s = s };
    defer ops.deinit();
    // Window 2 attended distances; spread positions so the window actually cuts.
    const layer = ref_attn.Layer{
        .heads = 2,
        .kv_heads = 2,
        .head_dim = 3,
        .d_rel = 2,
        .extent = 4,
        .qk_threshold = 1e30,
        .rel_threshold = 1e30,
        .window = 2,
    };
    try attendCase(a, &ops, layer, 4, 91, true);
}

/// Caso bloque corto (`1 <= nq <= 16`): la ruta del kernel contra la de ops y contra
/// `ref_attn.attendRows`. Las filas del bloque ocupan las últimas T posiciones del KV.
fn attendDecodeCase(
    a: std.mem.Allocator,
    ops: *Ops,
    layer: ref_attn.Layer,
    t: usize,
    nh: usize,
    seed: u64,
    spread: bool,
) !void {
    const heads: usize = layer.heads;
    const kvh: usize = layer.kv_heads;
    const hd: usize = layer.head_dim;
    const dr: usize = layer.d_rel;
    const ext: usize = layer.extent;
    const q = try gpuRand(a, t * heads * hd, seed);
    defer a.free(q);
    const k = try gpuRand(a, nh * kvh * hd, seed + 1);
    defer a.free(k);
    const v = try gpuRand(a, nh * kvh * hd, seed + 2);
    defer a.free(v);
    const r = try gpuRand(a, t * heads * dr, seed + 3);
    defer a.free(r);
    const gate = try gpuRand(a, t * heads * hd, seed + 4);
    defer a.free(gate);
    const sinks = try gpuRand(a, t * heads, seed + 5);
    defer a.free(sinks);
    const proj = try gpuRand(a, dr * ext, seed + 6);
    defer a.free(proj);
    const qs = try gpuRand(a, heads * hd, seed + 7);
    defer a.free(qs);
    const ks = try gpuRand(a, kvh * hd, seed + 8);
    defer a.free(ks);
    const rs = try gpuRand(a, heads * dr, seed + 9);
    defer a.free(rs);
    const kv_pos = try a.alloc(u32, nh);
    defer a.free(kv_pos);
    for (0..nh) |i| kv_pos[i] = if (spread) @intCast(i * 3) else @intCast(i);
    const q_pos = try a.alloc(u32, t);
    defer a.free(q_pos);
    for (0..t) |i| q_pos[i] = kv_pos[nh - t + i];

    const qh = try f32Data(q, &.{ @intCast(t), @intCast(heads * hd) });
    defer _ = mlx.mlx_array_free(qh);
    const kh = try f32Data(k, &.{ @intCast(nh), @intCast(kvh * hd) });
    defer _ = mlx.mlx_array_free(kh);
    const vh = try f32Data(v, &.{ @intCast(nh), @intCast(kvh * hd) });
    defer _ = mlx.mlx_array_free(vh);
    const rh = try f32Data(r, &.{ @intCast(t), @intCast(heads * dr) });
    defer _ = mlx.mlx_array_free(rh);
    const gh = try f32Data(gate, &.{ @intCast(t), @intCast(heads * hd) });
    defer _ = mlx.mlx_array_free(gh);
    const sh = try f32Data(sinks, &.{ @intCast(t), @intCast(heads) });
    defer _ = mlx.mlx_array_free(sh);
    const ph = try f32Data(proj, &.{ @intCast(dr), @intCast(ext) });
    defer _ = mlx.mlx_array_free(ph);
    const qsh = try f32Data(qs, &.{@intCast(heads * hd)});
    defer _ = mlx.mlx_array_free(qsh);
    const ksh = try f32Data(ks, &.{@intCast(kvh * hd)});
    defer _ = mlx.mlx_array_free(ksh);
    const rsh = try f32Data(rs, &.{@intCast(heads * dr)});
    defer _ = mlx.mlx_array_free(rsh);
    const scales = Scales{ .q = qsh, .k = ksh, .r = rsh };

    const ref_out = try a.alloc(f32, t * heads * hd);
    defer a.free(ref_out);
    try ref_attn.attendRows(a, layer, q, k, v, r, gate, sinks, qs, ks, rs, proj, q_pos, kv_pos, ref_out);

    // Ruta del kernel (`attention` con nq == t).
    const got = try attention(ops, layer, qh, kh, vh, rh, gh, sh, scales, ph, q_pos, kv_pos);
    try mlx.check(mlx.mlx_array_eval(got));
    try expectClose(ref_out, (mlx.mlx_array_data_float32(got) orelse return error.HostRead)[0 .. t * heads * hd]);

    // Ruta de ops (mismo camino, sin kernel).
    const got_ops = try attentionImpl(ops, layer, qh, kh, vh, rh, gh, sh, scales, ph, q_pos, kv_pos, false, false, null);
    try mlx.check(mlx.mlx_array_eval(got_ops));
    try expectClose(ref_out, (mlx.mlx_array_data_float32(got_ops) orelse return error.HostRead)[0 .. t * heads * hd]);
}

test "inkling2_ops: attention decode (nq=1) kernel matches ref_attn and the ops route, global layers, nh=1,7,40,5000,12000" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const a = testing.allocator;
    // GQA 4 q heads / 2 kv heads, extent 3 < las distancias (tau pasado del piso).
    const layer = ref_attn.Layer{
        .heads = 4,
        .kv_heads = 2,
        .head_dim = 3,
        .d_rel = 2,
        .extent = 3,
        .qk_threshold = 1.5,
        .rel_threshold = 1.5,
        .n_floor = 2,
        .alpha = 0.5,
        .v_norm_eps = 1e-6,
    };
    for ([_]usize{ 1, 7, 40, 5000, 12000 }) |nh| {
        var o = Ops{ .s = s };
        defer o.deinit();
        try attendDecodeCase(a, &o, layer, 1, nh, 71 + nh, false);
    }
}

test "inkling2_ops: attention decode (nq=1) split-KV path matches ref_attn and the ops route, global layer, nh=30000" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const a = testing.allocator;
    // nh=30000 > 2048: la ruta del kernel parte el KV en S=min(ceil(nh/1024),64) trozos.
    const layer = ref_attn.Layer{
        .heads = 4,
        .kv_heads = 2,
        .head_dim = 3,
        .d_rel = 2,
        .extent = 3,
        .qk_threshold = 1.5,
        .rel_threshold = 1.5,
        .n_floor = 2,
        .alpha = 0.5,
        .v_norm_eps = 1e-6,
    };
    var o = Ops{ .s = s };
    defer o.deinit();
    try attendDecodeCase(a, &o, layer, 1, 30000, 30071, false);
}

test "inkling2_ops: attention decode (nq=1) kernel matches ref_attn and the ops route, local window layer, nh=1,7,40,5000,12000" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const a = testing.allocator;
    // Window 5: las distancias 0..4 se atienden, el resto se corta; posiciones pegadas para que
    // la ventana corte de verdad.
    const layer = ref_attn.Layer{
        .heads = 3,
        .kv_heads = 1,
        .head_dim = 4,
        .d_rel = 2,
        .extent = 8,
        .qk_threshold = 1e30,
        .rel_threshold = 1e30,
        .window = 5,
    };
    for ([_]usize{ 1, 7, 40, 5000, 12000 }) |nh| {
        var o = Ops{ .s = s };
        defer o.deinit();
        try attendDecodeCase(a, &o, layer, 1, nh, 131 + nh, false);
    }
}

test "inkling2_ops: attention block kernel T=2,5,8,16 matches ref_attn and the ops route, global layers, nh=5000" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const a = testing.allocator;
    // GQA 4 q heads / 2 kv heads, extent 3 < las distancias (tau pasado del piso).
    const layer = ref_attn.Layer{
        .heads = 4,
        .kv_heads = 2,
        .head_dim = 3,
        .d_rel = 2,
        .extent = 3,
        .qk_threshold = 1.5,
        .rel_threshold = 1.5,
        .n_floor = 2,
        .alpha = 0.5,
        .v_norm_eps = 1e-6,
    };
    for ([_]usize{ 2, 5, 8, 16 }) |t| {
        var o = Ops{ .s = s };
        defer o.deinit();
        try attendDecodeCase(a, &o, layer, t, 5000, 200 + t, false);
    }
}

test "inkling2_ops: attention block kernel T=2,5,8,16 matches ref_attn and the ops route, local window layer, nh=5000" {
    try mlx.requireGpu();
    const s = mlx.gpuStream();
    defer _ = mlx.mlx_stream_free(s);
    const a = testing.allocator;
    // Window 5: cada fila r (posición pos+r) atiende solo las distancias 0..4 hasta su posición;
    // con T filas el bloque entero debe cortarse por su propia máscara causal.
    const layer = ref_attn.Layer{
        .heads = 3,
        .kv_heads = 1,
        .head_dim = 4,
        .d_rel = 2,
        .extent = 8,
        .qk_threshold = 1e30,
        .rel_threshold = 1e30,
        .window = 5,
    };
    for ([_]usize{ 2, 5, 8, 16 }) |t| {
        var o = Ops{ .s = s };
        defer o.deinit();
        try attendDecodeCase(a, &o, layer, t, 5000, 300 + t, false);
    }
}
