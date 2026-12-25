//! Per-token log-probability computation (`TokenLogprob`, `LogprobEntry`, exact f64 log-softmax,
//! and 8-lane SIMD top-k prefilter). Extracted from `src/generate.zig` for modular decode state.
const std = @import("std");
const mlx = @import("../tensor.zig");

pub const LogprobEntry = struct {
    token_id: u32,
    logprob: f64,
};

pub const TokenLogprob = struct {
    token_id: u32,
    logprob: f64,
    top: []LogprobEntry,

    pub fn deinit(self: TokenLogprob, allocator: std.mem.Allocator) void {
        allocator.free(self.top);
    }
};

pub fn computeTokenLogprob(
    allocator: std.mem.Allocator,
    logits: mlx.mlx_array,
    s: mlx.mlx_stream,
    chosen_id: u32,
    top_n: u32,
    defined_vocab: usize,
) !TokenLogprob {
    const host = mlx.engine.enter(s);
    defer host.end();

    const shape = mlx.getShape(logits);
    if (shape.len == 0) return error.InvalidLogitsShape;
    const vocab_i = shape[shape.len - 1];
    if (vocab_i <= 0) return error.InvalidLogitsShape;
    const vocab: usize = @intCast(vocab_i);

    var row = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(row);
    if (shape.len == 1) {
        try mlx.check(mlx.mlx_reshape(&row, logits, &[_]c_int{vocab_i}, 1, s));
    } else if (shape.len == 2) {
        if (shape[0] == 1) {
            try mlx.check(mlx.mlx_reshape(&row, logits, &[_]c_int{vocab_i}, 1, s));
        } else {
            var sliced = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sliced);
            try mlx.check(mlx.mlx_slice(&sliced, logits, &[_]c_int{ shape[0] - 1, 0 }, 2, &[_]c_int{ shape[0], vocab_i }, 2, &[_]c_int{ 1, 1 }, 2, s));
            try mlx.check(mlx.mlx_reshape(&row, sliced, &[_]c_int{vocab_i}, 1, s));
        }
    } else if (shape.len == 3) {
        if (shape[0] == 1 and shape[1] == 1) {
            try mlx.check(mlx.mlx_reshape(&row, logits, &[_]c_int{vocab_i}, 1, s));
        } else {
            var sliced = mlx.mlx_array_new();
            defer _ = mlx.mlx_array_free(sliced);
            try mlx.check(mlx.mlx_slice(&sliced, logits, &[_]c_int{ shape[0] - 1, shape[1] - 1, 0 }, 3, &[_]c_int{ shape[0], shape[1], vocab_i }, 3, &[_]c_int{ 1, 1, 1 }, 3, s));
            try mlx.check(mlx.mlx_reshape(&row, sliced, &[_]c_int{vocab_i}, 1, s));
        }
    } else return error.InvalidLogitsShape;

    var row_f32: mlx.mlx_array = .{ .ctx = null };
    defer if (row_f32.ctx != null) {
        _ = mlx.mlx_array_free(row_f32);
    };
    const src_f32: mlx.mlx_array = if (mlx.mlx_array_dtype(row) != .float32) blk: {
        row_f32 = mlx.mlx_array_new();
        try mlx.check(mlx.mlx_astype(&row_f32, row, .float32, s));
        break :blk row_f32;
    } else row;

    var contiguous = mlx.mlx_array_new();
    defer _ = mlx.mlx_array_free(contiguous);
    try mlx.check(mlx.mlx_contiguous(&contiguous, src_f32, false, s));
    try mlx.check(mlx.mlx_array_eval(contiguous));
    const ptr = mlx.mlx_array_data_float32(contiguous) orelse return error.LogitsUnreadable;
    return computeTokenLogprobFromSlice(allocator, ptr[0..vocab], chosen_id, top_n, defined_vocab);
}

/// The largest finite value of a logits row, 8 lanes at a time; a row with no finite value reports 0.
/// `@max` is order-independent and f32->f64 is exact, so the result equals the scalar `v > max` scan.
pub fn rowMaxFinite(row: []const f32) f64 {
    const F = @Vector(8, f32);
    const B = @Vector(8, u1);
    const inf: F = @splat(std.math.inf(f32));
    var acc: F = @splat(-std.math.inf(f32));
    var i: usize = 0;
    while (i + 8 <= row.len) : (i += 8) {
        const v: F = row[i..][0..8].*;
        const gt: B = @bitCast(v > acc);
        const finite: B = @bitCast(@abs(v) != inf);
        acc = @select(f32, @as(@Vector(8, bool), @bitCast(gt & finite)), v, acc);
    }
    var m: f32 = -std.math.inf(f32);
    inline for (0..8) |l| m = @max(m, acc[l]);
    while (i < row.len) : (i += 1) {
        const v = row[i];
        if (!std.math.isFinite(v)) continue;
        if (v > m) m = v;
    }
    return if (std.math.isFinite(m)) @floatCast(m) else 0.0;
}

/// 4-lane f64 `exp(x)` for finite `x <= 0`: Cody-Waite range reduction (`ln2_hi` exact for `|k| <= 1024`)
/// plus degree-13 Estrin polynomial (< 1 ULP on `[-708, 0]`, exact `1.0` at `0.0`). Values `<= -708.0`
/// flush cleanly to `0.0` (their true magnitude `< 3.3e-308` adds zero bits to any softmax sum `>= 1.0`).
pub inline fn expNegF64x4(x: @Vector(4, f64)) @Vector(4, f64) {
    const F = @Vector(4, f64);
    const I = @Vector(4, i64);
    const U = @Vector(4, u64);
    const S = @Vector(4, u6);
    const min_x: F = @splat(-708.0);
    const inv_ln2: F = @splat(1.44269504088896340736);
    const ln2_hi: F = @splat(0.69314718036912381649017333984375);
    const ln2_lo: F = @splat(1.90821492927058770002e-10);
    const xc = @max(x, min_x);
    const k = @round(xc * inv_ln2);
    const r = @mulAdd(F, -k, ln2_lo, @mulAdd(F, -k, ln2_hi, xc));
    const r2 = r * r;
    const r4 = r2 * r2;
    const r8 = r4 * r4;
    const p01 = @mulAdd(F, r, @as(F, @splat(1.0)), @as(F, @splat(1.0)));
    const p23 = @mulAdd(F, r, @as(F, @splat(1.0 / 6.0)), @as(F, @splat(1.0 / 2.0)));
    const p45 = @mulAdd(F, r, @as(F, @splat(1.0 / 120.0)), @as(F, @splat(1.0 / 24.0)));
    const p67 = @mulAdd(F, r, @as(F, @splat(1.0 / 5040.0)), @as(F, @splat(1.0 / 720.0)));
    const p89 = @mulAdd(F, r, @as(F, @splat(1.0 / 362880.0)), @as(F, @splat(1.0 / 40320.0)));
    const p1011 = @mulAdd(F, r, @as(F, @splat(1.0 / 39916800.0)), @as(F, @splat(1.0 / 3628800.0)));
    const p1213 = @mulAdd(F, r, @as(F, @splat(1.0 / 6227020800.0)), @as(F, @splat(1.0 / 479001600.0)));
    const q0 = @mulAdd(F, r2, p23, p01);
    const q1 = @mulAdd(F, r2, p67, p45);
    const q2 = @mulAdd(F, r2, p1011, p89);
    const s0 = @mulAdd(F, r4, q1, q0);
    const s1 = @mulAdd(F, r4, p1213, q2);
    const poly = @mulAdd(F, r8, s1, s0);
    const ki: I = @intFromFloat(k);
    const scale_bits: U = @bitCast((ki + @as(I, @splat(1023))) << @as(S, @splat(52)));
    const res = poly * @as(F, @bitCast(scale_bits));
    return @select(f64, x <= min_x, @as(F, @splat(0.0)), res);
}

/// Sum of `exp(v - max_val)` over finite entries of `row`, 4 f64 lanes at a time; requires `max_val >= v` for every
/// finite `v` in `row` (as returned by `rowMaxFinite`).
pub fn sumExpFinite(row: []const f32, max_val: f64) f64 {
    const F = @Vector(4, f64);
    const max_v: F = @splat(max_val);
    const inf_v: F = @splat(std.math.inf(f64));
    const neg_inf: F = @splat(-std.math.inf(f64));
    var acc: F = @splat(0.0);
    var i: usize = 0;
    while (i + 4 <= row.len) : (i += 4) {
        const v: F = @floatCast(@as(@Vector(4, f32), row[i..][0..4].*));
        const finite: @Vector(4, bool) = @abs(v) < inf_v;
        acc += expNegF64x4(@select(f64, finite, v - max_v, neg_inf));
    }
    var sum_exp: f64 = @reduce(.Add, acc);
    while (i < row.len) : (i += 1) {
        const v: f64 = @floatCast(row[i]);
        if (std.math.isFinite(v)) sum_exp += @exp(v - max_val);
    }
    return sum_exp;
}

pub fn computeTokenLogprobFromSlice(
    allocator: std.mem.Allocator,
    raw_logits: []const f32,
    chosen_id: u32,
    top_n: u32,
    defined_vocab: usize,
) !TokenLogprob {
    const valid_vocab: usize = if (defined_vocab > 0) @min(raw_logits.len, defined_vocab) else raw_logits.len;
    const max_val: f64 = rowMaxFinite(raw_logits[0..valid_vocab]);
    const sum_exp: f64 = sumExpFinite(raw_logits[0..valid_vocab], max_val);
    const log_sum_exp: f64 = @log(@max(sum_exp, 1e-300));

    const chosen_lp: f64 = if (chosen_id < valid_vocab) blk: {
        const v: f64 = @floatCast(raw_logits[chosen_id]);
        if (!std.math.isFinite(v)) break :blk -1e9;
        const lp = (v - max_val) - log_sum_exp;
        break :blk if (lp == 0.0) 0.0 else lp;
    } else -1e9;

    const k: usize = @min(@as(usize, top_n), valid_vocab);
    const top = try allocator.alloc(LogprobEntry, k);
    errdefer allocator.free(top);
    if (k == 0) {
        return .{ .token_id = chosen_id, .logprob = chosen_lp, .top = top };
    }

    const Cand = struct { val: f64, id: u32 };
    const isBetter = struct {
        fn f(a: Cand, b: Cand) bool {
            if (a.val != b.val) return a.val > b.val;
            return a.id < b.id;
        }
    }.f;
    const heap = try allocator.alloc(Cand, k);
    defer allocator.free(heap);

    const offerTopK = struct {
        fn f(logits: []const f32, idx: usize, kk: usize, hp: []Cand) void {
            const v_raw: f64 = @floatCast(logits[idx]);
            const cand = Cand{ .val = if (std.math.isFinite(v_raw)) v_raw else -std.math.inf(f64), .id = @intCast(idx) };
            if (!isBetter(cand, hp[0])) return;
            hp[0] = cand;
            var cur: usize = 0;
            while (true) {
                const left = cur * 2 + 1;
                if (left >= kk) break;
                const right = left + 1;
                const worst_child = if (right < kk and isBetter(hp[left], hp[right])) right else left;
                if (isBetter(hp[cur], hp[worst_child])) {
                    const tmp = hp[cur];
                    hp[cur] = hp[worst_child];
                    hp[worst_child] = tmp;
                    cur = worst_child;
                } else break;
            }
        }
    }.f;

    var filled: usize = 0;
    var idx: usize = 0;
    while (idx < valid_vocab and filled < k) : (idx += 1) {
        const v_raw: f64 = @floatCast(raw_logits[idx]);
        const v: f64 = if (std.math.isFinite(v_raw)) v_raw else -std.math.inf(f64);
        heap[filled] = .{ .val = v, .id = @intCast(idx) };
        var cur = filled;
        while (cur > 0) {
            const parent = (cur - 1) / 2;
            if (isBetter(heap[parent], heap[cur])) {
                const tmp = heap[parent];
                heap[parent] = heap[cur];
                heap[cur] = tmp;
                cur = parent;
            } else break;
        }
        filled += 1;
    }

    const F = @Vector(8, f32);
    const B = @Vector(8, u1);
    while (idx + 8 <= valid_vocab) : (idx += 8) {
        const thr: f32 = @floatCast(heap[0].val);
        const v: F = raw_logits[idx..][0..8].*;
        const ge: B = @bitCast(v >= @as(F, @splat(thr)));
        const nan: B = @bitCast(v != v);
        const keep_nan: B = @splat(@intFromBool(thr == -std.math.inf(f32)));
        const hit: @Vector(8, bool) = @bitCast(ge | (nan & keep_nan));
        if (!@reduce(.Or, hit)) continue;
        inline for (0..8) |l| {
            if (hit[l]) offerTopK(raw_logits, idx + l, k, heap);
        }
    }
    while (idx < valid_vocab) : (idx += 1) offerTopK(raw_logits, idx, k, heap);

    std.mem.sortUnstable(Cand, heap, {}, struct {
        fn lessThan(_: void, a: Cand, b: Cand) bool {
            return isBetter(a, b);
        }
    }.lessThan);

    for (heap, top) |c, *dst| {
        const lp = if (std.math.isFinite(c.val)) blk: {
            const raw = (c.val - max_val) - log_sum_exp;
            break :blk if (raw == 0.0) 0.0 else raw;
        } else -1e9;
        dst.* = .{ .token_id = c.id, .logprob = lp };
    }

    return .{
        .token_id = chosen_id,
        .logprob = chosen_lp,
        .top = top,
    };
}
