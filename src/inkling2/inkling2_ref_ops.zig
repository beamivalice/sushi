//! Inkling-2's plain CPU f32 reference ops. These are the oracle the Metal kernels are checked against
//! later: simple, obviously correct loops, no SIMD, no cleverness. The graph they must match is the MLX
//! reference in `/Users/siu/testing/mlx-serve-ref/src/plugins/inkling2/layers.zig` (`l2Clip`, `shortConv`,
//! `dynamicConv`, `route`, and `expertSum`'s soft-capped SwiGLU). All tensors are flat slices, row-major,
//! with explicit sizes as arguments; the only error is `error.ShapeMismatch`.
const std = @import("std");

/// The single error these ops return: an input slice's size does not match the explicit sizes in the args.
pub const Error = error{ShapeMismatch};

fn sigmoid(z: f32) f32 {
    return 1.0 / (1.0 + @exp(-z));
}

/// `sigmoid(router[e] · x)` for expert `e`; `router` is `[experts, hidden]`.
fn expertScore(x: []const f32, router: []const f32, e: usize, hidden: usize) f32 {
    var dot: f32 = 0;
    for (0..hidden) |i| dot += router[e * hidden + i] * x[i];
    return sigmoid(dot);
}

/// Window row `r` of `[prev | x]` (the window is `K-1` rows of `prev` — zeros when `prev` is null, the
/// sequence's start — followed by `seq` rows of `x`). Rows before `K-1` read `prev`, later rows read `x`.
fn windowRow(r: usize, c: usize, x: []const f32, prev: ?[]const f32, ch: usize, kernel: usize) f32 {
    if (r < kernel - 1) {
        if (prev) |p| return p[r * ch + c];
        return 0;
    }
    return x[(r - (kernel - 1)) * ch + c];
}

/// `v = x * scale`, then each row of `row_len` is scaled in place by `min(threshold / (sqrt(sum(v^2)) + 1e-6), 1)`;
/// `scale` is per-column, length `row_len`, optional (`v = x` when null). Mirrors `l2Clip` in layers.zig.
pub fn l2Clip(x: []f32, row_len: usize, scale: ?[]const f32, threshold: f32) Error!void {
    if (row_len == 0 or x.len % row_len != 0) return error.ShapeMismatch;
    if (scale) |sc| {
        if (sc.len != row_len) return error.ShapeMismatch;
    }
    var r: usize = 0;
    while (r < x.len / row_len) : (r += 1) {
        const row = x[r * row_len ..][0..row_len];
        var ss: f32 = 0;
        for (row, 0..) |*v, i| {
            v.* = if (scale) |sc| v.* * sc[i] else v.*;
            ss += v.* * v.*;
        }
        const ratio = @min(threshold / (@sqrt(ss) + 1e-6), 1.0);
        for (row) |*v| v.* *= ratio;
    }
}

/// Causal depthwise conv plus the input, over `sqrt(K + 1)` — mirrors `shortConv` in layers.zig (conv1d with
/// the `[ch, K]` weight and groups = ch). For each `t, c`: `y = sum_j win[t + j][c] * w[c][j]` and
/// `out[t][c] = (y + x[t][c]) / sqrt(K + 1)`; the window is `[prev | x]`, `prev` is `[K-1, ch]` (null =
/// zeros), so tap K-1 multiplies the current row. `state_out` gets the window's last K-1 rows, `[K-1, ch]`.
pub fn shortConv(
    x: []const f32,
    seq: usize,
    ch: usize,
    w: []const f32,
    kernel: usize,
    prev: ?[]const f32,
    out: []f32,
    state_out: []f32,
) Error!void {
    if (kernel == 0 or ch == 0) return error.ShapeMismatch;
    if (x.len != seq * ch or out.len != seq * ch) return error.ShapeMismatch;
    if (w.len != ch * kernel) return error.ShapeMismatch;
    if (state_out.len != (kernel - 1) * ch) return error.ShapeMismatch;
    if (prev) |p| {
        if (p.len != (kernel - 1) * ch) return error.ShapeMismatch;
    }
    const inv = 1.0 / @sqrt(@as(f32, @floatFromInt(kernel + 1)));
    for (0..seq) |t| {
        for (0..ch) |c| {
            var y: f32 = 0;
            for (0..kernel) |j| {
                y += windowRow(t + j, c, x, prev, ch, kernel) * w[c * kernel + j];
            }
            out[t * ch + c] = (y + x[t * ch + c]) * inv;
        }
    }
    for (0..kernel - 1) |i| {
        for (0..ch) |c| {
            state_out[i * ch + c] = windowRow(seq + i, c, x, prev, ch, kernel);
        }
    }
}

/// Global layers' conv on k or v — mirrors `dynamicConv` in layers.zig. Each head's kernel is its static
/// one plus `taps_proj`, the one projected from the layer's input; plus the input, over `sqrt(2K + 1)`:
/// `out[t][c] = (y + x[t][c]) / sqrt(2K + 1)` with `y = sum_lag win[t + K - 1 - lag][c] *
/// (static[lag][c] + taps_proj[t][h][lag])`, `c = h * (ch / heads) + cc`. `static_w` is stored `[kernel,
/// ch]` (the release's `static_w [4, 1024]`): the reference transposes it to `[ch, kernel]` and reshapes to
/// `[heads, head_width, kernel]`, so the static tap is per channel while the projected tap is per head. Tap indexing: the reference's `taps[lag]` slices the window from `kernel - 1 - lag`, so
/// tap `lag` weighs window row `t + K - 1 - lag` — lag 0 is the current row, lag K-1 the oldest.
/// `state_out` gets the window's last K-1 rows, `[K-1, ch]`, as in `shortConv`.
pub fn dynamicConv(
    x: []const f32,
    seq: usize,
    ch: usize,
    heads: usize,
    taps_proj: []const f32,
    static_w: []const f32,
    kernel: usize,
    prev: ?[]const f32,
    out: []f32,
    state_out: []f32,
) Error!void {
    if (kernel == 0 or ch == 0 or heads == 0 or ch % heads != 0) return error.ShapeMismatch;
    if (x.len != seq * ch or out.len != seq * ch) return error.ShapeMismatch;
    if (taps_proj.len != seq * heads * kernel) return error.ShapeMismatch;
    if (static_w.len != kernel * ch) return error.ShapeMismatch;
    if (state_out.len != (kernel - 1) * ch) return error.ShapeMismatch;
    if (prev) |p| {
        if (p.len != (kernel - 1) * ch) return error.ShapeMismatch;
    }
    const hw = ch / heads;
    const inv = 1.0 / @sqrt(@as(f32, @floatFromInt(2 * kernel + 1)));
    for (0..seq) |t| {
        for (0..heads) |h| {
            for (0..hw) |cc| {
                const c = h * hw + cc;
                var y: f32 = 0;
                for (0..kernel) |lag| {
                    const wtap = static_w[lag * ch + c] + taps_proj[(t * heads + h) * kernel + lag];
                    y += windowRow(t + kernel - 1 - lag, c, x, prev, ch, kernel) * wtap;
                }
                out[t * ch + c] = (y + x[t * ch + c]) * inv;
            }
        }
    }
    for (0..kernel - 1) |i| {
        for (0..ch) |c| {
            state_out[i * ch + c] = windowRow(seq + i, c, x, prev, ch, kernel);
        }
    }
}

/// The MoE experts' soft-capped SwiGLU — `expertSum` in layers.zig:
/// `out = gate_cap * tanh(gate / gate_cap) * sigmoid(gate) * up_cap * tanh(up / up_cap)`, elementwise.
pub fn softcapSwiGLU(gate: []const f32, up: []const f32, gate_cap: f32, up_cap: f32, out: []f32) Error!void {
    if (gate.len != up.len or up.len != out.len) return error.ShapeMismatch;
    for (gate, up, out) |gv, uv, *ov| {
        ov.* = gate_cap * std.math.tanh(gv / gate_cap) * sigmoid(gv) * (up_cap * std.math.tanh(uv / up_cap));
    }
}

/// The router's picks and their weights — mirrors `route` in layers.zig: `scores = sigmoid(router · x)`
/// with `router` `[experts, hidden]`; the top_k experts are picked by `scores + bias` (ties: lower index
/// first) and `idx_out` comes out sorted by descending `scores + bias`; the weights use the unbiased
/// scores alone: `scores[pick] / (sum(scores[picks]) + 1e-20) * route_scale`.
pub fn route(
    logits_in: []const f32,
    router: []const f32,
    bias: []const f32,
    top_k: usize,
    route_scale: f32,
    idx_out: []u32,
    w_out: []f32,
) Error!void {
    if (logits_in.len == 0) return error.ShapeMismatch;
    if (router.len % logits_in.len != 0) return error.ShapeMismatch;
    const hidden = logits_in.len;
    const experts = router.len / hidden;
    if (experts == 0 or top_k == 0 or top_k > experts) return error.ShapeMismatch;
    if (bias.len != experts) return error.ShapeMismatch;
    if (idx_out.len != top_k or w_out.len != top_k) return error.ShapeMismatch;
    var k: usize = 0;
    while (k < top_k) : (k += 1) {
        var best: usize = 0;
        var best_key = -std.math.inf(f32);
        for (0..experts) |e| {
            var taken = false;
            for (idx_out[0..k]) |p| {
                if (p == e) taken = true;
            }
            if (taken) continue;
            const kk = expertScore(logits_in, router, e, hidden) + bias[e];
            if (kk > best_key) {
                best = e;
                best_key = kk;
            }
        }
        idx_out[k] = @intCast(best);
    }
    var sum: f32 = 0;
    for (idx_out) |p| sum += expertScore(logits_in, router, p, hidden);
    for (idx_out, 0..) |p, i| {
        w_out[i] = expertScore(logits_in, router, p, hidden) / (sum + 1e-20) * route_scale;
    }
}

// ---------------------------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------------------------

test "l2Clip: a row under the threshold is untouched, a row over is scaled to the threshold" {
    // [3, 4] has norm 5 > 2.5, so it is scaled by 2.5 / (5 + 1e-6) ~= 0.5 -> [1.5, 2.0], norm ~= 2.5.
    // [0.3, 0.4] has norm 0.5 < 2.5, so ratio = min(2.5/0.5..., 1) = 1: unchanged.
    var x = [_]f32{ 3, 4, 0.3, 0.4 };
    try l2Clip(&x, 2, null, 2.5);
    try std.testing.expectApproxEqAbs(1.5, x[0], 1e-5);
    try std.testing.expectApproxEqAbs(2.0, x[1], 1e-5);
    const n1 = @sqrt(x[0] * x[0] + x[1] * x[1]);
    try std.testing.expectApproxEqAbs(2.5, n1, 1e-5);
    try std.testing.expectApproxEqAbs(0.3, x[2], 1e-6);
    try std.testing.expectApproxEqAbs(0.4, x[3], 1e-6);
    // With a per-column scale [1, 2]: [3, 4] -> v = [3, 8], norm sqrt(73); ratio scales it to 2.5.
    var y = [_]f32{ 3, 4 };
    const sc = [_]f32{ 1, 2 };
    try l2Clip(&y, 2, &sc, 2.5);
    const ny = @sqrt(y[0] * y[0] + y[1] * y[1]);
    try std.testing.expectApproxEqAbs(2.5, ny, 1e-5);
}

test "l2Clip: shape mismatches" {
    var x = [_]f32{ 1, 2, 3 };
    try std.testing.expectError(error.ShapeMismatch, l2Clip(&x, 2, null, 1.0));
    var y = [_]f32{ 1, 2 };
    const bad = [_]f32{1};
    try std.testing.expectError(error.ShapeMismatch, l2Clip(&y, 2, &bad, 1.0));
}

test "shortConv: tiny seq=2 ch=1 K=2 worked by hand" {
    // w = [2, 3], x = [1, 2], prev = null. Window rows: [0, x0, x1].
    // y0 = 0*2 + x0*3 = 3; y1 = x0*2 + x1*3 = 2 + 6 = 8.
    // out = (y + x) / sqrt(3): out0 = 4/sqrt(3) = 2.3094011, out1 = 10/sqrt(3) = 5.7735027.
    // state_out = the window's last K-1 = 1 row = [x1] = [2].
    const a = std.testing.allocator;
    const x = try a.alloc(f32, 2);
    defer a.free(x);
    x[0..2].* = [_]f32{ 1, 2 };
    const w = [_]f32{ 2, 3 };
    const out = try a.alloc(f32, 2);
    defer a.free(out);
    const state = try a.alloc(f32, 1);
    defer a.free(state);
    try shortConv(x, 2, 1, &w, 2, null, out, state);
    const r3 = @sqrt(3.0);
    try std.testing.expectApproxEqAbs(4.0 / r3, out[0], 1e-6);
    try std.testing.expectApproxEqAbs(10.0 / r3, out[1], 1e-6);
    try std.testing.expectApproxEqAbs(2.0, state[0], 1e-6);
}

test "shortConv: split in two calls equals one call over the whole sequence" {
    const a = std.testing.allocator;
    const seq: usize = 5;
    const ch: usize = 2;
    const k: usize = 3;
    const x = try a.alloc(f32, seq * ch);
    defer a.free(x);
    for (0..seq * ch) |i| x[i] = @as(f32, @floatFromInt(i)) * 0.37 - 1.1;
    var w: [ch * k]f32 = undefined;
    for (0..ch * k) |i| w[i] = @as(f32, @floatFromInt(i)) * 0.11 + 0.25;
    const out1 = try a.alloc(f32, seq * ch);
    defer a.free(out1);
    const st1 = try a.alloc(f32, (k - 1) * ch);
    defer a.free(st1);
    try shortConv(x, seq, ch, &w, k, null, out1, st1);
    // Split after 2 rows: the second call's prev is the first call's state.
    const out2a = try a.alloc(f32, 2 * ch);
    defer a.free(out2a);
    const st2a = try a.alloc(f32, (k - 1) * ch);
    defer a.free(st2a);
    try shortConv(x[0 .. 2 * ch], 2, ch, &w, k, null, out2a, st2a);
    const out2b = try a.alloc(f32, (seq - 2) * ch);
    defer a.free(out2b);
    const st2b = try a.alloc(f32, (k - 1) * ch);
    defer a.free(st2b);
    try shortConv(x[2 * ch ..], seq - 2, ch, &w, k, st2a, out2b, st2b);
    try std.testing.expectEqualSlices(f32, out2a[0 .. 2 * ch], out1[0 .. 2 * ch]);
    try std.testing.expectEqualSlices(f32, out2b, out1[2 * ch ..]);
    try std.testing.expectEqualSlices(f32, st2b, st1);
}

test "dynamicConv: tiny seq=1 ch=2 heads=2 K=2 worked by hand" {
    // static (stored [kernel, ch], ch = heads = 2 here) = [[1, 2], [3, 4]]: lag 0 -> [1, 2], lag 1 -> [3, 4].
    // taps_proj [1, 2, 2]: t0 h0 = [0.5, 1], t0 h1 = [0.25, 2]. x = [1, 1], prev = null.
    // Window rows: [0, x0] (K-1 = 1 zero row + 1 x row). Tap lag weighs row t + K-1-lag: lag 0 -> x0, lag 1 -> row 0 (zero).
    // h0: y = x0 * (1 + 0.5) = 1.5; h1: y = x0 * (2 + 0.25) = 2.25. hw = 1 so the weight is per head = per channel.
    // out = (y + x) / sqrt(5): out0 = 2.5/sqrt(5) = 1.1180340, out1 = 3.25/sqrt(5) = 1.4534165.
    // state = the window's last 1 row = [x0, x1] = [1, 1].
    const a = std.testing.allocator;
    const x = [_]f32{ 1, 1 };
    const taps = [_]f32{ 0.5, 1, 0.25, 2 };
    const static_w = [_]f32{ 1, 2, 3, 4 };
    const out = try a.alloc(f32, 2);
    defer a.free(out);
    const state = try a.alloc(f32, 2);
    defer a.free(state);
    try dynamicConv(&x, 1, 2, 2, &taps, &static_w, 2, null, out, state);
    const r5 = @sqrt(5.0);
    try std.testing.expectApproxEqAbs(2.5 / r5, out[0], 1e-6);
    try std.testing.expectApproxEqAbs(3.25 / r5, out[1], 1e-6);
    try std.testing.expectEqualSlices(f32, &[_]f32{ 1, 1 }, state);
}

test "dynamicConv: split in two calls equals one call over the whole sequence" {
    const a = std.testing.allocator;
    const seq: usize = 5;
    const ch: usize = 4;
    const heads: usize = 2;
    const k: usize = 3;
    const x = try a.alloc(f32, seq * ch);
    defer a.free(x);
    for (0..seq * ch) |i| x[i] = @as(f32, @floatFromInt(i)) * 0.23 + 0.4;
    var taps: [seq * heads * k]f32 = undefined;
    for (0..seq * heads * k) |i| taps[i] = @as(f32, @floatFromInt(i)) * 0.07 - 0.3;
    var static_w: [k * ch]f32 = undefined;
    for (0..k * ch) |i| static_w[i] = @as(f32, @floatFromInt(i)) * 0.13 + 0.05;
    const out1 = try a.alloc(f32, seq * ch);
    defer a.free(out1);
    const st1 = try a.alloc(f32, (k - 1) * ch);
    defer a.free(st1);
    try dynamicConv(x, seq, ch, heads, &taps, &static_w, k, null, out1, st1);
    const split: usize = 2;
    const out2a = try a.alloc(f32, split * ch);
    defer a.free(out2a);
    const st2a = try a.alloc(f32, (k - 1) * ch);
    defer a.free(st2a);
    try dynamicConv(x[0 .. split * ch], split, ch, heads, taps[0 .. split * heads * k], &static_w, k, null, out2a, st2a);
    const out2b = try a.alloc(f32, (seq - split) * ch);
    defer a.free(out2b);
    const st2b = try a.alloc(f32, (k - 1) * ch);
    defer a.free(st2b);
    try dynamicConv(
        x[split * ch ..],
        seq - split,
        ch,
        heads,
        taps[split * heads * k ..],
        &static_w,
        k,
        st2a,
        out2b,
        st2b,
    );
    try std.testing.expectEqualSlices(f32, out2a, out1[0 .. split * ch]);
    try std.testing.expectEqualSlices(f32, out2b, out1[split * ch ..]);
    try std.testing.expectEqualSlices(f32, st2b, st1);
}

test "softcapSwiGLU: hand case and shape mismatch" {
    const a = std.testing.allocator;
    const gate = try a.alloc(f32, 2);
    defer a.free(gate);
    const up = try a.alloc(f32, 2);
    defer a.free(up);
    const out = try a.alloc(f32, 2);
    defer a.free(out);
    // gate = 2, up = -1, caps 2 and 3:
    // out = 2*tanh(1) * sigmoid(2) * 3*tanh(-1/3)
    //     = 1.5231883 * 0.8807971 * (-0.9645408) = -1.2940435.
    // gate = 0, up = 5: tanh(0) = 0, so out = 0.
    gate[0..2].* = [_]f32{ 2, 0 };
    up[0..2].* = [_]f32{ -1, 5 };
    try softcapSwiGLU(gate, up, 2, 3, out);
    try std.testing.expectApproxEqAbs(-1.2940435, out[0], 1e-6);
    try std.testing.expectApproxEqAbs(0.0, out[1], 1e-7);
    try std.testing.expectError(error.ShapeMismatch, softcapSwiGLU(gate, gate[0..1], 2, 3, out));
}

test "route: the bias changes the pick but the weights use the scores alone" {
    const a = std.testing.allocator;
    const hidden: usize = 2;
    const experts: usize = 3;
    const x = try a.alloc(f32, hidden);
    defer a.free(x);
    x[0..2].* = [_]f32{ 1, 1 };
    // router rows: e0 = [1, 0], e1 = [0, 1], e2 = [2, 2]; dots = [1, 1, 4].
    // scores = sigmoid([1, 1, 4]) = [0.7310586, 0.7310586, 0.9820138].
    // bias = [0, 0.2, -10] -> keys [0.7310586, 0.9310586, -9.017986]: e2 (top score) is dropped,
    // the top-2 by key are e1 then e0, so idx_out = [1, 0] (descending key).
    // Weights by score alone: sum = 2 * 0.7310586, each weight = 0.5 * route_scale = 0.5.
    const router = try a.alloc(f32, experts * hidden);
    defer a.free(router);
    router[0..6].* = [_]f32{ 1, 0, 0, 1, 2, 2 };
    const bias = try a.alloc(f32, experts);
    defer a.free(bias);
    bias[0..3].* = [_]f32{ 0, 0.2, -10 };
    const idx = try a.alloc(u32, 2);
    defer a.free(idx);
    const w = try a.alloc(f32, 2);
    defer a.free(w);
    try route(x, router, bias, 2, 1.0, idx, w);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 1, 0 }, idx);
    try std.testing.expectApproxEqAbs(0.5, w[0], 1e-6);
    try std.testing.expectApproxEqAbs(0.5, w[1], 1e-6);
}

test "route: shape mismatches" {
    const a = std.testing.allocator;
    const x = try a.alloc(f32, 2);
    defer a.free(x);
    x[0..2].* = [_]f32{ 1, 1 };
    const router = [_]f32{ 1, 0, 0, 1, 2, 2 }; // experts = 3, hidden = 2
    const bias = [_]f32{ 0, 0.2 }; // wrong: 2 != 3
    const idx = try a.alloc(u32, 2);
    defer a.free(idx);
    const w = try a.alloc(f32, 2);
    defer a.free(w);
    try std.testing.expectError(error.ShapeMismatch, route(x, &router, &bias, 2, 1.0, idx, w));
    const bias2 = [_]f32{ 0, 0.2, -10 };
    try std.testing.expectError(error.ShapeMismatch, route(x, &router, &bias2, 4, 1.0, idx, w)); // top_k > experts
    const idx1 = try a.alloc(u32, 1);
    defer a.free(idx1);
    try std.testing.expectError(error.ShapeMismatch, route(x, &router, &bias2, 2, 1.0, idx1, w[0..1]));
}

test "dynamicConv: the static tap is per channel, the projected tap per head" {
    // seq=1, ch=4, heads=2 (head width 2), K=2, x = [1, 1, 1, 1], prev = null: only lag 0 (the current row) counts.
    // static [K, ch]: lag 0 = [1, 2, 3, 4]; taps_proj [1, heads, K]: h0 lag0 = 10, h1 lag0 = 20.
    // y = [1+10, 2+10, 3+20, 4+20] = [11, 12, 23, 24]; out = (y + 1) / sqrt(5).
    const x = [_]f32{ 1, 1, 1, 1 };
    const taps = [_]f32{ 10, 0, 20, 0 };
    const static_w = [_]f32{ 1, 2, 3, 4, 0, 0, 0, 0 };
    var out: [4]f32 = undefined;
    var state: [4]f32 = undefined;
    try dynamicConv(&x, 1, 4, 2, &taps, &static_w, 2, null, &out, &state);
    const r5 = @sqrt(5.0);
    for ([_]f32{ 12, 13, 24, 25 }, out) |want, got| try std.testing.expectApproxEqAbs(want / r5, got, 1e-5);
}

test "route: never picks the same expert twice when expert 0 wins first" {
    // dots = [5, 1, 0] -> expert 0 has the top key; the second pick must be expert 1, not 0 again.
    const x = [_]f32{1};
    const router = [_]f32{ 5, 1, 0 };
    const bias = [_]f32{ 0, 0, 0 };
    var idx: [2]u32 = undefined;
    var w: [2]f32 = undefined;
    try route(&x, &router, &bias, 2, 1.0, &idx, &w);
    try std.testing.expectEqualSlices(u32, &[_]u32{ 0, 1 }, &idx);
}

/// Depth attention (SGLang `block_attn_res` -> `kernels/ops/attention/inkling2_attn_res.py`): each token mixes its
/// `sources` (the closed blocks, then the partial block) with a softmax over sources. Per token and source `n`:
/// `s_n = rsqrt(mean(x_n^2) + 1e-6)`, `logit_n = (x_n · q) * s_n` with `q = query * hidden^-0.5` (`scale_queries`),
/// and `out = sum_n softmax(logit)_n * x_n`, times `s_n` too when `normalize_values` (the release sets it).
/// `addend`, when given, is added to the LAST source before anything else (`mlp_input` off a block boundary passes
/// `(partial, attn_output)`). `sources` are `[tokens, hidden]` each; `query` is `[hidden]` (one query; a global
/// layer's three queries are three calls); `out` is `[tokens, hidden]`.
pub fn depthAttend(
    sources: []const []const f32,
    addend: ?[]const f32,
    query: []const f32,
    tokens: usize,
    hidden: usize,
    normalize_values: bool,
    out: []f32,
) Error!void {
    if (sources.len == 0 or query.len != hidden or out.len != tokens * hidden) return error.ShapeMismatch;
    for (sources) |s| if (s.len != tokens * hidden) return error.ShapeMismatch;
    if (addend) |a| if (a.len != tokens * hidden) return error.ShapeMismatch;
    const max_sources = 64;
    if (sources.len > max_sources) return error.ShapeMismatch;
    const q_scale = 1.0 / @sqrt(@as(f32, @floatFromInt(hidden)));
    const last = sources.len - 1;
    for (0..tokens) |t| {
        var stat: [max_sources]f32 = undefined;
        var logit: [max_sources]f32 = undefined;
        var top: f32 = -std.math.inf(f32);
        for (sources, 0..) |s, n| {
            var sum_sq: f32 = 0;
            var dot: f32 = 0;
            for (0..hidden) |i| {
                var x = s[t * hidden + i];
                if (n == last) if (addend) |a| {
                    x += a[t * hidden + i];
                };
                sum_sq += x * x;
                dot += x * query[i] * q_scale;
            }
            stat[n] = 1.0 / @sqrt(sum_sq / @as(f32, @floatFromInt(hidden)) + 1e-6);
            logit[n] = dot * stat[n];
            top = @max(top, logit[n]);
        }
        var total: f32 = 0;
        for (0..sources.len) |n| {
            logit[n] = @exp(logit[n] - top);
            total += logit[n];
        }
        const row = out[t * hidden ..][0..hidden];
        @memset(row, 0);
        for (sources, 0..) |s, n| {
            const p = logit[n] / total * (if (normalize_values) stat[n] else 1.0);
            for (0..hidden) |i| {
                var x = s[t * hidden + i];
                if (n == last) if (addend) |a| {
                    x += a[t * hidden + i];
                };
                row[i] += p * x;
            }
        }
    }
}

test "depthAttend: a zero query averages the sources, normalize_values rescales each to unit rms" {
    // tokens=1, hidden=2, sources a=[1,1] (rms 1), b=[3,3] (rms 3), q=0 -> equal weights 1/2.
    const a = [_]f32{ 1, 1 };
    const b = [_]f32{ 3, 3 };
    const q = [_]f32{ 0, 0 };
    var out: [2]f32 = undefined;
    try depthAttend(&.{ &a, &b }, null, &q, 1, 2, false, &out);
    try std.testing.expectApproxEqAbs(@as(f32, 2), out[0], 1e-5);
    // normalized: each source over its rms -> [1,1] and [1,1] -> mean 1 (eps 1e-6 moves it ~1e-6).
    try depthAttend(&.{ &a, &b }, null, &q, 1, 2, true, &out);
    try std.testing.expectApproxEqAbs(@as(f32, 1), out[1], 1e-4);
}

test "depthAttend: the logit is the dot over the rms, the addend joins the last source" {
    // hidden=2, q=[2,0]*sqrt(2) so q_scaled=[2,0]; a=[1,1] rms 1 -> logit 2; b=[0,0]+addend[3,3] rms 3 -> logit 6/3=2.
    const a = [_]f32{ 1, 1 };
    const b = [_]f32{ 0, 0 };
    const add = [_]f32{ 3, 3 };
    const q = [_]f32{ 2 * @sqrt(2.0), 0 };
    var out: [2]f32 = undefined;
    try depthAttend(&.{ &a, &b }, &add, &q, 1, 2, false, &out);
    // equal logits -> (1 + 3) / 2 = 2.
    try std.testing.expectApproxEqAbs(@as(f32, 2), out[0], 1e-4);
    try std.testing.expectError(error.ShapeMismatch, depthAttend(&.{ &a, &b }, &add, &q, 1, 3, false, &out));
}
